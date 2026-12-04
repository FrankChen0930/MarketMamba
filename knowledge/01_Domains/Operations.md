# Operations

## Metadata

- Status: `CANONICAL_DOMAIN_NOTE`
- Owner: MarketMamba maintainers
- Last reviewed: 2026-10-21
- Authority topics: shadow ledger, resumable orchestration, incident/read-model boundaries
- Update triggers: Phase A review, merge, deployment, schema, or operational-policy change

## Purpose

Describe the target operational control plane and its current implementation/review boundary.
The 2026-10-20 review is bounded engineering evidence recovery, not Human approval.

## Current Boundary

2026-10-21 closure supersedes pending-integration observations below:
Human-authorized ff-only placed fixed `89f9496` on WSL development main.
Pre/post bounded suites passed. Phase A is integrated locally, **not deployed**.
See [integration closure](../../reports/production_phase_a_integration_closure.md).

Current candidate `integration/phase-a-task5` combines verified Snapshot and
Task 4 sources without changing production authority. Human approved Task 4
limited engineering at `1e119ef`; Task 5 limited offline engineering is now
Human-approved at `1c5250e`. Final Phase A acceptance/integration is pending.
See [final engineering review](../../reports/production_phase_a_integration_review.md)
and the preserved [pre-decision report](../../reports/production_phase_a_shadow_ledger.md).
The older review observations below are historical, not the current approval gate.
No training, live fetch, main merge or deployment occurred.

Phase A builds a shadow operational ledger around existing workflows. It records runs, attempts, stages, artifacts, and checks with leases/fencing and transactional behavior. It does not own or redefine data-fetch success, model correctness, broker execution, or publication.

## Authority

Current unmerged implementation is `integration/phase-a-task5@1c5250e`,
primarily under `V6/marketmamba/ops/`. Original
`feature/production-phase-a-shadow-ledger@f5b0ff3` remains historical source.
The production architecture audit at `docs/production-system-architecture-audit@9efed7b` defines the roadmap.

## Inputs

Observed workflow events, stage outcomes, artifact identities, validation checks, lease ownership, and timestamps.

## Outputs

Append/transaction-backed operational records and read-only projections/CLI views.

## Current Implementation

Current update (2026-10-21): Human approved Task 4 limited engineering correctness
at `1e119ef`, bound to the verified historical evidence index and 12 raw records.
See `knowledge/02_History/Decisions/20261021-task4-human-approval.json`.
Task 5 limited offline engineering approval is separately recorded in
`knowledge/02_History/Decisions/20261021-task5-human-approval.json`.
The following earlier observations remain historical; no deployment is implied.

Tasks 1–3 are completed and reviewed. Task 4 has implementation and sanitizer fixes, but correctness approval is not established. Task 5 has not started. The branch is unmerged, not deployed, and requires human review.

The isolated follow-up `fix/phase-a-task4-evidence@46df7b3402f85877a5fc55600d53b15a6f3a7849`
fixes Task 4 artifact aggregation when multiple stages reference one identity.
Original `f5b0ff3` remains unchanged. Offline ops 70/70 and mocked fetch-only 3/3
pass; independent engineering review has no Required finding. The candidate's
`research/production-system/phase-a/task4-evidence-recovery.json` indexes original
spec/report hashes, RED/GREEN evidence and remaining gates. Not merged or deployed.

## Evidence Classes

- Ledger transaction and invariant tests: component evidence.
- Review approval: merge-readiness evidence.
- Deployment/runtime observation: operational evidence, currently absent for Phase A.

## Current vs Legacy / Research

Existing scripts own their actual work. Phase A observes and records rather than replacing them. Notification policy, incident workflow, and atomic publication remain later roadmap concerns.

## Invariants

- Run/attempt/stage identities are stable and idempotent.
- Lease and fencing prevent stale writers from claiming ownership.
- Artifact/check provenance is recorded transactionally.
- Projections are read-only derivations.
- Shadow status never implies production deployment.

## Window18 branch-local manual pilot

`development/v7-window18-manual-collector` adds a manual-only CLI and bounded CSV QC,
UNMERGED/NOT_DEPLOYED. W18 exactCSV one-shot budget is consumed; no daily scheduler,
production authority or data/research admission. Raw/manifest recovery reuses v1
snapshot/W09 guards; original QC/source remains immutable, revised diagnostic separate.
Root `.artifacts/window18-manual-pilot` has actual bytes; same-host restore is not
independent backup (BACKUP_PENDING). See [pilot evidence](../../research/v7/window18-evidence.json).

## Known Limitations

Task 4/5 scoped approvals do not certify production. Production notifications,
incidents and whole-pipeline publication/recovery remain later phases.
Long-ledger performance, live provider behavior and host power loss are untested.
The following paragraphs preserve earlier evidence gaps, not current gates.

At the earlier `46df7b3` checkpoint, the sequential rebuild test did not test
an uncommitted concurrent writer or a commit midway through reading a projection.
SQLite BEGIN supports snapshot consistency in the implementation, but that is
not a direct test result in that original test. Sanitizer cases pass; Human correctness review remains
pending. Task 5 must supply process crash/restart/replay and overhead evidence;
thread ordering and injected replace failure are not substitutes. The projection
scans historical artifact identities and watermark tables; long-ledger cost is
not yet benchmarked. No Task 5 work is authorized by this note.

Follow-up `1e119ef855f8fd319f774162beca0bd729d4b921` on the same isolated
Task 4 branch closes those two evidence gaps: five real-process tests, 12
scenarios including an explicit no-BEGIN negative control. Full ops 75/75 and
mocked fetch regression 3/3 pass; independent isolation review/test run passed,
no Required/Critical finding. Production code unchanged. Raw before/during/after
states, identities, counts, process exits and digests are indexed in the existing
Task 4 evidence package. Human correctness decision is now ready for review,
not granted. SIGKILL evidence is limited to an uncommitted ledger writer, not
publication recovery or the Task 5 full replay program.

## Do Not Use / Do Not Mix

- Do not treat ledger success as proof that an upstream fetch/model/trade is correct.
- Do not deploy or merge the Phase A branch based on this note.
- Do not let a projection mutate ledger state.

## Important Paths

- `feature/production-phase-a-shadow-ledger@f5b0ff3:V6/marketmamba/ops/`
- `docs/production-system-architecture-audit@9efed7b`
- [Current State](../00_Project_Map/Current_State.md)

## Related Domains

[Production](Production.md), [Training](Training.md), [Portfolio](Portfolio.md), [UI](UI.md)

## Update Triggers

Update after review approval, branch merge, schema or lease-policy change, Task 5 implementation, or any deployment.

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

## Bounded autonomous engineering — 2026-10-21

The [Charter](../GOVERNANCE.md#autonomous-development-charter--2026-10-21)
records Human-authorized CPU engineering and proposal boundaries. The sole backlog
remains research/v7/research-program.md. This is a development workflow, not a
new operations architecture, scheduler, MAS system or production authority.
The first window is isolated from main6d74d738 and stops after bounded completion.

## Charter integration — 2026-10-21

Window01 source/governance is now LOCAL_DEVELOPMENT_INTEGRATED / NOT_DEPLOYED
at exactf7af348 (supersedes its branch-local status only). Pre/post CPU regression
and authority checks are in [integration evidence](../../research/v7/charter-integration-20261021.json).
A separate Human-authorized cross-domain CPU window may proceed in isolation;
research contracts, formal data, production and StrictSTOP boundaries are unchanged.

## Window32 prospective research preparation

[W32 proposal](../../research/v7/window32-shadow-contract.json) and [readiness](../../research/v7/window32-readiness.json) define Synthetic-only prediction-first publication and delayed-label gates, UNMERGED/NOT_DEPLOYED. This is neither the existing fetch-only ops/shadow.py nor a V6 ranking serving change. Actual Shadow activation, exact time/source/missing rules and2026model preparation remain blocked/unapproved. W19 task/runtime/artifacts untouched; its policy is read only as a pinned Git source reference.

## Window35 finite collector closure / offline recovery

[W35 evidence](../../research/v7/window35-evidence.json) verifies the protected W19 five-session10GET record without modifying its task or data. Existing main snapshot/QC/restore suffice for reading; no diverged runtime is merged. New offline recovery decisions/append-only claims separate normal/content/network budgets and single-child retry chains; [R1 closure](../../research/v7/window35-review-closure.json) closes the retained NO_GO finding. Actual live normal/recovery dispatcher and new limited Task activation remain unimplemented/unapproved, UNMERGED/NOT_DEPLOYED. BACKUP_PENDING; task expiry language is tied to observed_at, never assumed elapsed.

## Ruflo development collaboration — 2026-11-19

Human-approved development-only integration reuses official Claude/Codex CLI workers and DualModeOrchestrator. The [project adapter](../../tools/project_agents/runtime.mjs), [contract](../../tools/project_agents/integration-contract.json) and [operator guide](../../docs/operations/ruflo.md) cover bounded explicit background jobs, process-group cancellation, retained isolated worktrees and durable non-authoritative memory. This is separate from Phase A operational ledger and production schedulers; no trading/research readiness or source authority changes. UNMERGED / NOT_DEPLOYED; no automatic retry or periodic tasks.

## DataFetch 部分日修補候選 — 2026-12-01

[工程報告](../../reports/fetcher_partial_day_20261201.md)：主 checkout `/home/frank/projects/MarketMamba/.artifacts/fetcher-fix-20261201/` 的部分日候選經 schema 修訂，margin／daytrade／generic 六來源依既有 Arrow schema（含欄位順序、型別、Date/date、metadata）驗新日後寫回，舊列不經 pandas round-trip；字串日用 YYYY-MM-DD，無損轉換失敗 WARNING 跳過該日，成功日整日替換。124 項相關測試通過，含兩種日期型別、保留列逐值／IPC bytes、跨日隔離及六份正式 schema 模板；正式 parquet 僅讀 schema、不讀資料列。patch 仍基於正式 main@8b82a68 的 Human dirty working-tree bytes；正式 apply --check 與隔離重建通過。未 apply、回填 Data、取得資料、啟動 DataFetch／GPU、改排程或提交；三個正式 Human 修改保留。最近5個已有日／前20日中位數80%仍是啟發式，未驗證 source PIT、完整 universe 或交易就緒。`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`；下一步為獨立審查／Human acceptance，production authority 與外部 runtime observation 不變。

## DataFetch migration candidate — 2026-12-04

[操作計畫](../../docs/operations/datafetch-wsl-migration.md)與[報告](../../reports/datafetch_migration_20261204.md)記錄新 Ubuntu-24.04 Python 3.11.15 精簡環境及人工 shadow。正式 config 無覆寫入口，因此 helper 在 import mkdir 前重定向 DATA_DIR／PROCESSED_DIR／MODELS_DIR／RESULTS_DIR；不改正式 source 或 .env，不回寫影子資料，影子只記本地通知。多日影子／Windows bat 真實驗收／Human 正式切換決定仍未完成；候選不改 production ownership、scheduler authority 或交易門檻。原已存在 Python 3.12 venv 保留身份與恢復條件見報告，不自動清理。UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED / SHADOW_ENGINEERING_ONLY。
