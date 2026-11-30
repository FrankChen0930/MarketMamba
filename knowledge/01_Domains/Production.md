# Production

## Metadata

- Status: `CANONICAL_DOMAIN_NOTE_WITH_UNKNOWN`
- Owner: MarketMamba maintainers
- Last reviewed: 2026-09-22
- Authority topics: observed scheduling, production boundary, deployment status
- Update triggers: scheduler observation, deployment, runtime ownership, or promotion change

## Purpose

State what is actually operating today and keep that separate from available code and target architecture.

## Current Boundary

The latest recorded observation (2026-09-22 13:21 Asia/Taipei) found the Windows task `MarketMamba_DataFetch` enabled and invoking D: `V6/scripts/v62_daily.bat --fetch-only` via `wscript.exe`/`run_hidden.vbs`. The batch uses `wsl -d Ubuntu`, `mamba_env`, and the D: checkout. Last run was 2026-09-21 22:30 with Task result 0, corroborated by the 22:39 fetch-only exit=0 log. The full V6.2 schedule is disabled. V7 remains research/shadow work, not a promoted production trading system.

## Authority

Current state and runtime observations are indexed by [Current State](../00_Project_Map/Current_State.md) and [Authority Map](../00_Project_Map/Authority_Map.md). The production audit at `docs/production-system-architecture-audit@9efed7b` defines target direction, not deployed fact.

## Inputs

Scheduled fetch configuration, provider data, runtime environment, and explicit promotion/deployment records.

## Outputs

Fetched data and, only in manually invoked legacy flows, downstream V6.2 processing. No V7 production publication is established.

## Current Implementation

- Observed active: fetch-only task, Windows checkout `main@8b82a68`; WSL development `main@3b0df0f` is a distinct checkout at observation time.
- Available but not actively scheduled: full V6.2 daily pipeline in `V6/run_v62_daily.py`.
- Research/shadow only: Phase A ledger work and corrected V7 experiments.
- API/UI deployment: `UNKNOWN`.

Runtime observations have a seven-day TTL; the new Scheduler observation expires on 2026-09-29 13:21 Asia/Taipei. After that, readers must emit `STALE_OBSERVATION` rather than assume the scheduler is unchanged. Ten daily Parquet date maxima reached 2026-09-21, but the log stock-universe delta warning prevents calling the data fully validated. Live API/UI deployment remains `UNKNOWN`.

## Evidence Classes

- Timestamped host observation within TTL: current operational evidence.
- Code/config present: capability, not proof it is running.
- Audit/roadmap: target state, not deployment.

## Current vs Legacy / Research

V6.2 is the legacy operational code path. Corrected V7, E1, and Phase A are not deployed. Phase A work is unmerged and explicitly shadow-only.

## Invariants

- Never infer running/deployed state from source code alone.
- Preserve fetch-only versus full-pipeline distinction.
- Promotion requires explicit evidence and review.
- Expired observations become warnings, not silently refreshed claims.

## Known Limitations

Live API/UI status, service ownership, and external scheduler state are unknown beyond recorded observations.

## Do Not Use / Do Not Mix

- Do not describe V7 research artifacts as production signals.
- Do not treat Phase A ledger events as broker execution.
- Do not infer active full-pipeline scheduling from the batch file’s existence.

## Important Paths

- [Current State](../00_Project_Map/Current_State.md)
- Legacy runner: `V6/run_v62_daily.py`
- Fetch wrapper: `V6/scripts/v62_daily.bat`
- Target audit: `docs/production-system-architecture-audit@9efed7b`
- Shadow implementation: `feature/production-phase-a-shadow-ledger@f5b0ff3:V6/marketmamba/ops/`

## Related Domains

[Operations](Operations.md), [Portfolio](Portfolio.md), [UI](UI.md), [Research](Research.md)

## Update Triggers

Update after a fresh host observation, scheduler change, deployment, model promotion, or change in API/UI service ownership.

## DataFetch 部分日修補候選 — 2026-12-01

[工程報告](../../reports/fetcher_partial_day_20261201.md)：主 checkout `/home/frank/projects/MarketMamba/.artifacts/fetcher-fix-20261201/` 的部分日候選經 schema 修訂，margin／daytrade／generic 六來源依既有 Arrow schema（含欄位順序、型別、Date/date、metadata）驗新日後寫回，舊列不經 pandas round-trip；字串日用 YYYY-MM-DD，無損轉換失敗 WARNING 跳過該日，成功日整日替換。124 項相關測試通過，含兩種日期型別、保留列逐值／IPC bytes、跨日隔離及六份正式 schema 模板；正式 parquet 僅讀 schema、不讀資料列。patch 仍基於正式 main@8b82a68 的 Human dirty working-tree bytes；正式 apply --check 與隔離重建通過。未 apply、回填 Data、取得資料、啟動 DataFetch／GPU、改排程或提交；三個正式 Human 修改保留。最近5個已有日／前20日中位數80%仍是啟發式，未驗證 source PIT、完整 universe 或交易就緒。`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`；下一步為獨立審查／Human acceptance，production authority 與外部 runtime observation 不變。
