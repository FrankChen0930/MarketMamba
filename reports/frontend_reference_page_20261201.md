# 參考線前端候選交接 — 2026-12-01

狀態：`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。完成工程候選不等於 Human acceptance，也不代表公開網站已更新。

## Completed

新增 `/reference`，在 Home 最上方放主要入口並保留全部既有導覽；V6.2、V6.1、Conviction 的 Layout 每個子頁都顯示「已停更（最後資料 2026-08-24），請見參考線」。舊頁未刪除。主導覽保留窄螢幕橫向捲動空間。

參考線頁呈現 reference_status、最新成功日、generated_at（台北）、late、過期判定、BLOCKED 原因、前50名／展開全部、NAV與同可交易宇宙等權基準、累積報酬、策略／基準持股與交易紀錄、B190 LightGBM／h20／policy 成本假設。資料未提供原始模型分數，使用 rank／percentile；空名稱顯示破折號。沒有現金欄位，不以持股總值代替 NAV。僅1個NAV點時明示尚無曲線。

載入中、無訊號、待開盤、讀取失敗、部分帳本失敗與 BLOCKED 均有明確狀態。重新載入會清除先前資料，避免錯誤時默默沿用舊成功畫面。頁面可手動刷新，不建立自動工作、wakeups或排程。

## Changed

以下皆為本指派 worktree 的原始碼／文件；沒有 worktree `.artifacts`。

- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/App.jsx`：新增路由。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/components/AppLayout.jsx`：參考線導覽、舊版提示及移除每日更新舊說法。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/layout.css`：導覽可水平捲動。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/pages/Home.jsx`：主要入口與歷史展示標示。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/pages/BreadthLayout.jsx`：V6.2停更提示。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/pages/ConvictionLayout.jsx`：Conviction停更提示。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/pages/LegacyLayout.jsx`：V6.1停更提示與修正舊導向。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/pages/Reference.jsx`：參考線頁與各區狀態。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/pages/Reference.css`：沿用既有色彩／panel／響應式與焦點樣式。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/api/reference.js`：公開檔載入，status先行、部分失敗隔離、latest／daily一致性。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/api/referenceContract.mjs`：v2解析、格式拒收與過期判定純函式。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/src/api/referenceCalendar.json`：僅公開日曆檔名／SHA及50個休市日，不含私有路徑。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/scripts/check-reference.mjs`：離線解析／過期／載入錯誤檢查。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/app/frontend/scripts/fixtures/reference-v2.json`：實際公開JSON縮樣及原檔SHA／commit／筆數。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/knowledge/00_Project_Map/Current_State.md`：新增候選狀態一段。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/knowledge/01_Domains/UI.md`：新增branch-local UI能力與限制。
- `/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference/reports/frontend_reference_page_20261201.md`：本報告。

## Decisions

沿用既有 `src/api`／`pages`／`reports`／knowledge 結構，沒有建立替代實作或報告樹；新增 `app/frontend/scripts/fixtures` 是使用者要求的獨立、無網路 node 檢查入口與真實縮樣，不加入測試框架／套件。使用既有 React、Recharts、axios、lucide-react。node_modules 原先不存在，依未修改的 package-lock 執行 npm ci；不更改依賴版本。

公開來源唯讀：`https://raw.githubusercontent.com/FrankChen0930/MarketMamba/live-results/data/reference/`。實作前以 git show 讀取 `origin/live-results` README、status/latest/daily/nav/holdings/trades，並閱讀公開 v2 契約及 2026-11-28 決定；沒有猜欄位。先讀 status 再並行抓 latest 與三個帳本，並驗證對應 daily。status／latest日期不同、latest／daily內容不同或daily讀取失敗，排名拒收；部分paper檔失敗不冒充0績效。BLOCKED仍可呈現先前成功日，但不標作本次成功。

過期使用台北時間已收盤（13:30）的交易日：超過3日顯示「資料過期」。2026／2027官方休市來自與公開header三個SHA完全匹配的日曆，只投影closure日期；未知年份／身份變更／未來日期為「無法判定（不視為最新）」。未提供的observed補班或臨時休市不猜測，頁面明示可能誤差。這是UI freshness規則，不是交易或PIT認證。

## Evidence

公開檔身份：`origin/live-results@311e3d23c8583961b861a77fdb3f8bac190cb140`。latest及daily均為2026-11-30、1685檔，generated_at `2026-12-01T03:25:02.468721+08:00`、late=false；狀態OK。NAV 1列，持股1030列，交易1030列。完整公開檔在離線完整解析檢查皆可接受，latest／daily排名一致；測試fixture保留每檔source SHA，排名縮樣4列、其他表最多3列，**不把縮樣當作完整資料驗證**。2026-12-01 14:00台北的freshness結果為1個已收盤交易日、fresh。

日曆身份：window34-calendar.json `2b12282a166d3339dfe05e1f9a0937e76887120b4eeb0180ddf9d7fd73cde4d2`；w17-holidays.json `7fefe785ea7155a5004a2eb74486ad865ea5c4b5f02ee0cffbbdacb1ca2ea390`；twse_holidaySchedule_roc116_fetched20261129.json `df6e0f8fac14030c1cd2d7fd49ee915f9365d49b9d833c588d121567d49c0281`。三份來源既有檔只讀，未取得新市場資料。公開fixture與calendar不包含私有欄位或來源路徑。

實際檢查：

- `node scripts/check-reference.mjs`：exit 0，16組通過；含v2拒收、等長、null／負值、T6無訊號日、deterministic tie-break、3／4交易日、13:30邊界、週末／休市／跨年、未知日曆、BLOCKED、無訊號、status失敗、部分paper失敗、latest／daily不一致與抓取失敗。先驗證缺少implementation會失敗，再完成實作；T6-null回歸亦先紅後綠。
- `node --test src/api/*.test.mjs src/components/*.test.mjs`：exit 0，4個既有測試檔通過、0失敗。
- `npm run build`：exit 0，2405 modules，JS 1197.83 kB／gzip 350.86 kB、CSS 20.54 kB／gzip 4.69 kB；有 >500 kB chunk警告，未擴大範圍重構既有bundle。
- `npm run lint`：exit 1，58 errors／3 warnings。以同一ESLint對HEAD原始碼逐檔lintText，再與本次lintFiles的file／rule／message multiset比較：baseline與candidate均58／3，新增0、移除0；不是宣稱整個repo lint全綠。
- `npx vite preview --host 127.0.0.1 --port 4173 --strictPort` 與curl：`/reference` HTTP 200，index 458 bytes，含實際build JS／CSS引用。僅本機預覽，沒有部署。
- `npx eslint src/pages/Reference.jsx src/api/reference.js`：exit 0；兩份mjs的`node --check`：exit 0。
- fixture六個來源SHA逐一對照該source commit原檔，全部一致；calendar三份header身份吻合，50個休市日期無重複；三份本輪文件的Markdown連結皆存在；17個變更檔案全部在授權範圍，無node_modules／dist／.artifacts納入變更；`git diff --check`及包含untracked檔案的尾端空白掃描均通過。
- 最新build的`/reference` index與所引用`index-l_JBAgDt.js`（1197837 bytes）、`index-CPwc_LUv.css`（20545 bytes）全為HTTP 200。
- `check_knowledge_impact.py`納入17個tracked／untracked變更：exit 0、WARNING，指出Current State／UI更新與GOVERNANCE review。已更新前兩者，並核對GOVERNANCE：沒有更改治理政策或artifact authority，無需修改治理文件；History無影響。
- `knowledge_health.py --ci`：WARNING，Project Map／Agent Guides／Domains／Runtime Freshness／Generated Index均PASS；Governance／Authority Drift／Legacy Docs為WARNING，沒有FAIL，與改前類別相同。不以ACK略過structural gate。

## Remaining

瀏覽器互動、截圖、實際公開端CORS／可用性、跨裝置視覺驗收與Vercel整合未驗；Chromium啟動因缺少libnss3.so失敗，未安裝系統套件。HTTP index驗證不等於瀏覽器互動驗證。首頁／舊頁其餘歷史內容保留，不修舊版58個lint錯誤。既有npm依賴安裝報17項vulnerability，未改lockfile或執行audit fix。

## Blockers

沒有阻擋交付候選的工程問題；上述瀏覽器環境限制及既有lint問題保留揭露。公開檔沒有跨檔snapshot／bundle身份，即使日期與daily一致也無法完全排除同日partial publication；頁面明示此限制。無臨時休市／補班觀測資料的freshness仍有已揭露誤差，不升格為嚴格交易就緒。

## Next recommended action

由獨立審查者檢查程式與可用瀏覽器中的正常／BLOCKED／斷網／空資料／窄螢幕互動，再請Human acceptance；整合、commit、push、merge、部署不屬本輪。

## Project memory updated

已更新Current State與UI domain。Knowledge-impact：UI semantics與branch-local能力改變＝YES；production authority、runtime state、correctness threshold、canonical artifact supersession、deprecation＝NO（舊頁保留）。未建立額外memory樹或刷新runtime observation。

## Authority map updated

已檢查Authority_Map，無需修改：公開資料語義仍由既有v2契約／publisher／決定檔及原始JSON決定；本次只是branch-local consumer，不替代production／PIT／execution權威。

## Git status

起始clean、detached HEAD；結束保留本次原始碼／報告／knowledge的unstaged及untracked候選，無staged檔。node_modules、dist被ignore，不納入變更。依Human禁止commit，無法以clean worktree作完成條件，不能宣稱clean。

## Commit

未commit（Human本輪明確禁止）。base HEAD `b640b2f9a2fe8dbf08daf584d9b96c4940d1e94a`。

## Push

未push、merge或deploy；未使用公開網站自動部署路徑。

## Worktree

`/home/frank/projects/MarketMamba/.worktrees/ruflo-workers/run-mx4787nq-c3b962/builder_frontend_reference`。purpose：bounded reference frontend builder；owner/task：builder_frontend_reference；base：`b640b2f`，detached；本輪觀測2026-12-01（建立時間UNKNOWN，沿用既有指派worktree）；authority：工程候選，非production；artifact/merge dependency：公開schema v2與原始live-results身份；retired：N/A；移除前須保留這些未提交變更，完成審查／Human acceptance，不在本輪移除。

## Runtime/environment

WSL-native指派checkout，Node v24.19.0、npm 11.17.0、Vite8.0.10。`MARKETMAMBA_DATA_ROOT`未設定；本worktree的Data realpath沒有外部symlink目標，本輪未讀取正式Data。只讀既有公開git artifacts及指定日曆，沒有資料取得、GPU／Colab、模型訓練、後端／PersonalOS／V6/models／正式Data／排程／production修改，也沒有agents、wakeups或recurring jobs。伺服器預覽結束後停止。
