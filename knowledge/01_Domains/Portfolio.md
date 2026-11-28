# Portfolio

## F3c 每日參考模擬帳本 — 2026-11-29

[paper engine](../../tools/live_reference_paper.py)依[決定檔](../../tasks/decision-live-reference-20261128.md)以本金100萬、可交易前30檔等權／零股、每20實際交易日換股；基準是同宇宙等權同成本。佣金每邊0.1425%、賣方稅0.3%、每邊滑價0.1%，每日收盤NAV。訊號實際產生後才可在尚未開盤日模擬成交；補跑全標遲到，不回填歷史開盤。帳本每次從不可變訊號重播到as-of，相同輸入不重寫；合成測試比較逐日累積與任意日重建。

缺開盤不虛構成交，原持股保留／未買預算留現金。收盤缺價採tradability T6 `last_close` 第一個缺價即按最後觀測收盤模擬永久退出（含成本），記在發現缺價日以免回寫前日NAV；這是保守敏感度約定，沒有最後合格價即STOP，不授lifecycle或execution證據。公開持股只含股數與估值金額，不公開來源收盤價。[契約](../../docs/operations/live-reference-data-contract.md)記限制與schema。

本輪實際為`BLOCKED_NO_SIGNALS`，無NAV／持股／成交；F3b模型產物缺失，不能稱已待11/30建倉。詳[F3c報告](../../reports/live_reference_f3c_20261129.md)。`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`，不改既有研究或production portfolio。

## WP6 synthetic endpoint A candidate — 2026-11-27

[Human已選A](../../tasks/decision-forward-wp2-wp6-20261126.md)；[WP6](../../tools/forward_wp6.py)以明確s0…s252日曆獨立估值，首建含費、末日13:30 raw close、無terminal order。策略與比例成本基準相同252收益時鐘，模型ID切換不重設NAV／股數／buffer／pending／20-session相位；trial與formal不混接。未知持股估值或下市事件使整個paired結果失效；停牌只在明確合成status／source／as-of與最後合格價下私有標stale。開盲沿用WP5成熟／完整鏈／Human gate。舊 `portfolio.run_backtest/_simulate` 仍維持歷史terminal-open語義，未修改或裁尾冒稱新端點。

候選 **SYNTHETIC_CPU_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED**，拒絕非synthetic calendar。不授真實execution／PIT／lifecycle、來源綁定、正式T1或交易資格；[報告](../../reports/forward_wp6_20261127.md)記兩source mutants與驗證，獨立複核／Human acceptance待辦。

## P2 research accounting candidate — 2026-11-19

[Research engine](../../V6/research_lab/portfolio.py) 依 [P2 spec](../../tasks/spec-lowturnover-p2-20261119.md) 新增 hold_buffer_rank、min_fee、initial_capital。NAV、cash、order notional 都以初始 NAV=1 表示；notional × initial_capital 才是 TWD，不能再重複乘 NAV。緩衝只讀 signal-day eligible ranks，ties 以 code 排序；保留既有持股後按排名補缺。最低佣金逐策略委託收取，blocked／零委託不收；修訂 1 的 P2 基準只收比例成本，另列也收最低費用的 descriptive sensitivity，不能進確認性。P2全格明確啟用 preserve_frozen_overflow（含 buffer=top_k），P1預設關閉。凍結加選股數超過 top_k 時保留所有既有股數，不新增、不強制賣出可成交持股；terminal liquidation 不變。預設仍走原始比例成本路徑，另以 pre-P2 ace2eef 引擎的固定合成逐日報酬 hash 回歸。無整股／零股、券商或實際 execution 證據。UNMERGED / NOT_DEPLOYED；[tests](../../V6/research_lab/tests/test_p2.py) 與 [工程報告](../../reports/v7_p2_portfolio_engineering.md) 是 bounded 工程證據。

## Metadata

- Status: `CANONICAL_DOMAIN_NOTE`
- Owner: MarketMamba maintainers
- Last reviewed: 2026-09-20
- Authority topics: portfolio simulation boundary, deterministic accounting, legacy versus V7 paths
- Update triggers: portfolio contract, cost model, broker integration, or promotion change

## Purpose

Describe portfolio construction/accounting capabilities while preserving the distinction between legacy operation, V7 research simulation, and live execution.

## Current Boundary

`V6/v62_portfolio.py` belongs to the legacy V6.2 operational path. The V7 portfolio contract, engine, and journal are deterministic research components supporting targets, pending orders, fills, partial fills, costs, actions, NAV, hash-chain integrity, and replay. They are not a live broker.

## H1 fixture history slice

Exporter `V6/experimental/v7_portfolio_history.py` captures raw bytes and records
from a single shared lock, replays each event once and exports exact snapshots.
Operator fixture manifest and hashes are provenance declarations, not research
authenticity/admission. Output is atomic, limited to temporary/task artifacts.
See [H1 decision](../02_History/Decisions/20261021-portfolio-history-h1.json) and
[unit evidence](../../research/v7/portfolio-history-evidence.json). Branch-local
UNMERGED / NOT_DEPLOYED; existing accounting and Strict STOP remain unchanged.

Read-only API: `app/backend/routers/v7_portfolio.py`; opt-in main registration,
loopback clients, explicit pinned SHA-256, no stale cache or write methods. Local
launcher `app/backend/portfolio_history_local.py` reuses this router without legacy
startup. [Launch/evidence report](../../reports/v7_portfolio_history_acceptance.md).

## Authority

Current checked-in V7 portfolio code and tests define research behavior. Promotion or production ownership requires a separate explicit decision.

## Inputs

Scores, eligible universe, portfolio policy, prices/execution events, corporate actions, costs, and prior journal state.

## Outputs

Deterministic target positions, orders/fills, holdings/cash/NAV transitions, and auditable journal records.

## Current Implementation

CPU window 01, isolated `development/v7-cpu-window-01` (UNMERGED /
NOT_DEPLOYED): reproduced an AssertionError for a valid early signal after
a completed rebalance. The candidate returns a non-mutating not-due result
with deterministically ordered current holdings when no pending target exists.
The pending-target behavior and exact frequency boundary are preserved.
See [bounded plan/evidence](../../tasks/v7-cpu-development-window-01.md).
This is synthetic component engineering, not signal/portfolio research admission.
The same candidate also rejects invalid semantic journal transitions before
persistence, preserving existing bytes and replayability. Append/duplicate
responses derive from their locked prefix, not a later unlocked read.
Shared-lock reads now exclude in-progress append bytes. Five real-process
synthetic/fault-injection cases cover duplicate/conflict, concurrent reading,
durable-before-response SIGKILL retry and partial-tail refusal. No power-loss,
network-filesystem or uncooperative-writer guarantee is inferred.
Window 02 now closes that normalized quote collision with the same rejection
as the engine; unique whitespace keys and empty quotes remain legal. Local
60-test portfolio/process/health/audit regression passes, independent review
passes with no Critical/Required. Existing persisted
ambiguous/corrupt journals remain refused without repair. See the
[current checkpoint](../../tasks/v7-cpu-development-window-02.md). Duplicate
raw JSON members are also now rejected at all object depths (including escaped
equivalent names), before hash validation can discard ambiguity. Legal JSON
key order/whitespace/Unicode formatting remain readable; hashes are semantic
JSON integrity, not byte-level authentication. Two-unit window complete; no
research/production promotion.

The research engine models partial execution and deterministic state transitions with replayable hash-linked records. No active scheduler, broker adapter, or verified live-paper loop is established for V7.

## Evidence Classes

- Passing deterministic tests: component correctness evidence.
- Replay/hash-chain match: state-integrity evidence.
- Backtest result: research evidence only.
- Broker acknowledgement: would be external execution evidence; none is currently authoritative here.

## Current vs Legacy / Research

V6.2 portfolio behavior is legacy and may use different data/signal contracts. V7 portfolio components are research infrastructure and must not inherit production status from V6.2.

## Invariants

- Every state transition must be reproducible from prior state and events.
- Pending, partial, rejected, and filled quantities remain distinct.
- Costs and corporate actions are explicit inputs.
- Research portfolio output is not an execution confirmation.

## Known Limitations

No authoritative V7 broker integration, active scheduler, or live deployment has been established.

## Do Not Use / Do Not Mix

- Do not combine V6.2 portfolio state with V7 journals without migration.
- Do not call simulated fills live fills.
- Do not publish a V7 portfolio from strict labels while Phase 0 remains `STOP`.

## Important Paths

- Legacy portfolio: `V6/v62_portfolio.py`
- V7 contract: `V6/experimental/v7_portfolio_contract.py`
- V7 engine: `V6/experimental/v7_portfolio_engine.py`
- V7 journal: `V6/experimental/v7_portfolio_journal.py`

## Related Domains

[Models](Models.md), [Labels](Labels.md), [Execution](Execution.md), [Operations](Operations.md), [Production](Production.md)

## Update Triggers

Update when portfolio policy, cost/action semantics, journal schema, orchestration ownership, broker connection, or promotion status changes.

## Strategic recovery planning pointer — 2026-10-21

Current objective/implementation gaps are recorded in the
[dated recovery report](../../reports/v7_strategic_roadmap_recovery.md).
The sole active cross-domain backlog is the
[existing research program](../../research/v7/research-program.md#current-development-program--2026-10-21).
This pointer does not replace this domain's machine contracts or promote evidence.
Five CPU fixes have a verified integration candidate from `4c388de`, UNMERGED /
NOT_DEPLOYED. PORT-01–04 H1 fixture engineering is now COMPLETED_VERIFIED;
Human Product Slice Review remains pending. See the
[acceptance report](../../reports/v7_portfolio_history_acceptance.md). Strict Phase 0
STOP, E1 portfolio admission=false and production boundaries remain unchanged.

## Local H0 integration closure — 2026-10-21

The complete limited fixture History slice, five CPU fixes and UX/font correction
are LOCAL_DEVELOPMENT_INTEGRATED at exact4a66928, NOT_DEPLOYED. This supersedes
pre-H0 branch-local/pending-review status above; original implementation/acceptance
semantics remain unchanged. [Closure](../../reports/v7_portfolio_h0_integration_closure.md)
and [Human approval](../02_History/Decisions/20261021-portfolio-final-h0-approval.json).
No real data/model admission, formal performance policy or research approval.
Static UI UNMERGED badge is inherited candidate wording, not live Git status;
canonical state records local integration. No UX changes made during integration.
Strict Phase0 STOP/E1 BLOCKED/H2 unapproved. Stop; next Program needs separate scope.
