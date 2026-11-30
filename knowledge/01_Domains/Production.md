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

[工程報告](../../reports/fetcher_partial_day_20261201.md)記錄11/30部分市場事故（Human提供、未重新驗資料）與12/1離線修補：正式dirty working-tree來源隔離至主checkout `.artifacts/fetcher-fix-20261201/`，最近5個已有日對前20日中位數80%補抓、逐市場warning、摘要與既有一次重試；69測試通過，正式apply --check exit=0。沒有apply、正式Data讀寫、DataFetch實跑、排程或部署；`UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`。列數是啟發式，未滿20日baseline未知，超過最近5日不自動修復；不升格PIT／tradability／production evidence，也不刷新runtime observed_at。下一步為獨立審查／Human acceptance，正式採用另行授權。
