# F4：精簡公開格式與每晚編排

白話結論：公開每日檔已縮到約62KB，最新排名另附可交易前30檔；本機補算、模擬、打包與發布前驗證已用真實來源跑通 dry-run。**這次沒有建立正式 live-results worktree、沒有 commit／push、沒有註冊排程，也不是 Human acceptance。** Windows 包裝及遠端發布仍待協調者實機驗收。證據類別 `REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。

## 核准範圍、偵察與實作次序

- 本次依 `EXECUTE_APPROVED / builder_live_f4`，只做F4；不讀blind、不用網路、GPU、資料取得、付費算力、其他agents、wakeup／recurring jobs，不改正式Data、V6/models、Windows排程、凍結研究或production authority。
- 主checkout `/home/frank/projects/MarketMamba`；指派worktree `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx0yexse-428d75/builder_live_f4`，detached HEAD `c0563470f3ec170bef66bc2c5b601409959f94a4`，初始clean。既有worktrees已查，沒有再建開發worktree。只在測試的 `/tmp` repository 建commit。
- 依序查Current State、Authority Map、決定、公開契約、F3d實跑／相關工具與測試、PIT ledger Windows既有模式及Data domain。沿用現有tools／operations／tests／reports／knowledge結構；沒有新top-level tree。新nightly入口是既有工具缺少的流程編排，不另造資料／推論／模擬實作。
- 實作次序：先建立格式／BLOCKED／flock／暫存Git的RED測試，再做v2投影與schema、夜間編排、GREEN及相關regression，最後真實dry-run、knowledge gate及handoff。採測試驅動、系統化除錯與完成前驗證技能；沒有派其他agents。
- 輸出紀律偏差：首個偵察指令的head僅套用末項，工具因此截斷大量文件輸出；後續命令均將整組輸出限制為 `2>&1 | head -c 3000`，未再印完整diff、大檔或陣列。

## Changed

以下是主checkout的整合目標絕對路徑；本次實際修改保留在上述指派worktree，未整合到主checkout：

- `/home/frank/projects/MarketMamba/tools/live_reference_publish.py`：v2欄式、UTF-8緊湊JSON、每日150,000 bytes硬上限、top30、受限BLOCKED原因碼；完整包白名單／schema／欄長／top30驗證；明確release模式，專用orphan worktree、rsync同步、差異commit、失敗push下次重試，拒絕dirty／錯分支／異repo／含source歷史。
- `/home/frank/projects/MarketMamba/tools/live_reference_nightly.sh`：CPU-only、全鏈flock、auto補跑、paper、隔離staging、驗包、release；逐步時間／exit log，dry-run／no-push。只有具CLI JSON與durable對應日結果的BLOCKED可續行，其餘失敗不發布。
- `/home/frank/projects/MarketMamba/tools/live_reference_nightly.ps1`：DataFetch成功且6小時內guard、Ubuntu-24.04包裝、SKIP非0、Windows fallback及WSL canonical log。
- `/home/frank/projects/MarketMamba/docs/operations/live-reference-data-contract.md`：公開schema v2、明示v1不相容及還原方式；私有daily與v1投影不變。
- `/home/frank/projects/MarketMamba/docs/operations/live-reference-nightly.md`：路徑／旗標／手動補跑、建議事件＋08:00＋登入＋失敗每小時重試、StartWhenAvailable／IgnoreNew／不喚醒、復原／停用；無註冊動作。
- `/home/frank/projects/MarketMamba/tests/test_live_reference_f4.py`：格式大小／還原／top30、超限STOP、原因過濾、flock、暫存Git／orphan、無變更不commit、push重試、BLOCKED編排及錯誤STOP。
- `/home/frank/projects/MarketMamba/tests/test_live_reference_f3c.py`：latest按獨立v2 latest schema驗證；保留舊v1投影相關測試。
- `/home/frank/projects/MarketMamba/knowledge/00_Project_Map/Current_State.md`、`/home/frank/projects/MarketMamba/knowledge/00_Project_Map/Authority_Map.md`、`/home/frank/projects/MarketMamba/knowledge/01_Domains/Data.md`：同change記錄格式、編排、實跑及未啟用邊界。
- `/home/frank/projects/MarketMamba/reports/live_reference_f4_20261129.md`：本報告。

## Decisions

1. v2只改公開包；保留私有result.json及既有v1 projection，避免重寫不可變每日訊號。percentile為四位小數精度，JSON不補尾零。
2. 每日檔超過150,000 bytes直接STOP，不能截股票池以滿足體積。最新成功訊號與最新BLOCKED嘗試分開表達；前端先讀status。
3. dry-run仍跑真實本機推論／paper／publish與公開包驗證，但不建立正式worktree或commit／push；no-push才會本機commit。正式發布與Windows註冊留給協調者。
4. 首次orphan只含公開內容；既有分支若有source歷史或dirty即STOP。push失敗不rollback本機commit，也不force或自動fetch／merge。
5. 私有root沿用F3d可得新模型，不擅改舊root的pointer。隔離dry-run包不取代共用publish。

## Evidence

- RED：新增首輪4測試全部失敗，原因為舊逐列格式／缺原因碼／缺release與nightly；修正後新增與相關測試通過。
- 最終focused＋related命令：`PYTHONPATH=.:V6 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/frank/projects/ruflo-evaluation/pilot09/.venv/bin/python -m pytest tests/test_live_reference_f4.py tests/test_live_reference_f3c.py tests/test_live_reference.py tests/test_live_reference_calendar.py -q`。結果 **51 passed，66個既有Pandas警告，6.30秒，exit0**。初次擴大測試漏PYTHONPATH，3個舊測試ModuleNotFoundError；補正環境後全過，未為此修改實作。
- 新測試含2,000列欄式還原與大小、10,000列超限STOP；離線暫存Git驗首次orphan、無變更HEAD不動、push失敗保留commit、下次仍嘗試push、錯誤包／dirty／source歷史不發布。push測試沒有配置遠端，成功重試以mock驗呼叫，沒有網路。
- 真CLI dry-run：`LIVE_REFERENCE_CHECKOUT` 指向指派worktree，以真實F3d私有root跑 bash --dry-run；run／paper／publish／local-package／release各exit0，run as_of=2026-11-27、completed=[]、count0。首輪於2026-11-29 06:05:44～06:06:03 +08:00；後續以最終程式重跑留同log與machine evidence。
- 25 JSON／20個daily，daily **61,479～61,839 bytes**，全部小於150,000；latest **63,018 bytes**。最新11/27 **1,687列、tradable1,000、top30=30**。20訊號全部late；paper `PENDING_OPEN`，as_of=11/29、start_date=null、pending_open=11/30，NAV／持股／成交仍空。
- 隔離包：`/home/frank/projects/MarketMamba/.artifacts/live-reference/f4-20261129-builder/publish/`；完整log：`/home/frank/projects/MarketMamba/.artifacts/live-reference/nightly.log`；machine evidence：`/home/frank/projects/MarketMamba/.artifacts/live-reference/f4-20261129-builder/evidence.json`。
- latest SHA-256 `ccb3599c6c2426623b716f17b1d321c5d615795e0001b0d384f393991fee85eb`；status SHA-256 `f8bc98fbfa041c98375e8999cde5259395d9dfedfa624368e14925ee88f932e1`。machine evidence保存各公開檔案size／SHA、source／runtime identity，不能只憑此報告宣稱發布。

## Knowledge-impact Gate

| 問項 | 判斷 |
| --- | --- |
| Semantics | YES，公開格式v2；推論／資料／模擬語義不變 |
| Authority | YES，分支內公開契約v2；production／machine authority不變 |
| Subsystem boundary | YES，新增明確release與Windows wrapper界面 |
| Active runtime state | NO，只有有界dry-run，未啟用服務或排程 |
| Correctness gate | YES，公開包完整性／大小及release安全檢查 |
| Canonical artifact | YES，分支內公開資料契約升v2 |
| Deprecation | YES，公開v1讀者須遷移；私有v1投影保留 |
| Blocker／next decision | YES，接續Windows實機與發布驗收 |

Current State、Authority Map、Data domain已同步。check_knowledge_impact.py以全部11個實際變動（含untracked）執行，WARNING：canonical-knowledge規則要求review GOVERNANCE、report規則指向歷史索引。已人工核對治理：沿用GENERATED／TEMPORARY分類、保留歷史、不改政策；尚未建立正式發布worktree，首次啟用前由協調者補Worktree Register。沒有以ack跳過structural FAIL。

## 固定交接

- Completed：F4程式、文件、測試與真實dry-run；完成不等於Human acceptance。
- Changed：上述11個檔案，未stage。
- Decisions：公開v2、先完整驗包再release、BLOCKED可發布狀態但仍exit2、dry-run零Git mutation。
- Evidence：51 tests、25 JSON、20日及上述size／SHA／log；其餘最終checks如下。
- Remaining：Windows PowerShell語法／guard／TaskScheduler事件實機測試、前端v2適配、遠端認證／push／公開網頁端驗收；實際11/30建倉尚待觀測。
- Blockers：本環境無pwsh／Windows，不能驗真排程；本任務禁止push／commit／merge，故保留dirty交接。遠端／正式worktree尚未建立與驗收。
- Next recommended action：協調者獨立審查，整合後先Windows DryRun；另行核准排程與發布，不擅自啟用。
- Project memory updated：YES，Current State及Data domain。
- Authority map updated：YES，僅F4公開契約及未啟用邊界。
- Git status：初始clean；最終6個tracked modified＋5個untracked新增，無staged變更，不要求違反禁commit而製造clean。
- Commit：N/A；只有/tmp隔離測試repo有commit。
- Push：NONE；沒有可用遠端的測試push／網路，未push主repo。
- Worktree：上述指派worktree，未移除既有worktrees，正式live-results worktree未建立。
- Runtime/environment：WSL Linux、pilot09 Python、CPU-only、CUDA_VISIBLE_DEVICES=''、PYTHONPATH=worktree:worktree/V6、OMP／OpenBLAS／MKL各1 thread、資料root `/tmp/marketmamba-live-reference-runtime`。正式來源realpath `/mnt/d/Desktop/work/ProjectForMe/MarketMamba/Data/processed_v6` 唯讀；模型suffix dc7a22309c90及F3d既有manifests不變。未更新scheduler observed_at。


## 最終驗證與限制

- 最終程式第二次真dry-run於2026-11-29 06:09:25～06:09:43 +08:00完成，所有步驟exit0；release回報worktree_exists=false、committed=false、pushed=false。第二輪前後20個daily result、state、paper ledger共22檔SHA差異0，沒有新改寫私有訊號／帳本；模型及來源沒有執行重訓。
- Python AST（3檔）／JSON schema檢查與bash -n通過；32個公開輸出／source hash與976個本次變動Markdown本機連結驗證通過；公開包全檔白名單、schema、欄長／top30／大小驗證通過，25 JSON＋README共26檔身份已封存。
- knowledge_health.py --ci：exit0，Overall WARNING，Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index皆PASS。Governance的8筆warning、Authority Drift的11筆findings與同HEAD主checkout baseline一致，Legacy Docs結果亦相同；沒有structural FAIL，未擅改repin或legacy治理範圍。
- check_knowledge_impact.py已涵蓋全部11檔（含untracked）；GOVERNANCE經人工review，無政策變更需求；canonical knowledge已同步，不採NO_KNOWLEDGE_CHANGE_REQUIRED。
- git diff --check通過；最終detached HEAD不變，6 modified＋5 untracked、staged=0。主checkout另行唯讀status為clean；本任務禁止commit，故指派worktree有意保留dirty交接。
- 不可宣稱Windows guard、真遠端push、網站消費v2或scheduler已通過。本機參考輸出仍含current-vintage、來源修訂、還原價代理與survivorship限制，不升格為PIT認證、historical executable或verified trading evidence。
