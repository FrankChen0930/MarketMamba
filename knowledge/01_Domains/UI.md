# UI

## Metadata

- Status: `CANONICAL_DOMAIN_NOTE_WITH_UNKNOWN`
- Owner: MarketMamba maintainers
- Last reviewed: 2026-09-22
- Authority topics: API/UI code boundary, deployment uncertainty, publication safety
- Update triggers: API/frontend contract, deployment observation, or publication-path change

## Purpose

Map the user-facing code and prevent source presence or local candidates from being mistaken for deployed product behavior.

## Current Boundary

The repository contains a FastAPI backend at `app/backend/main.py` and a React frontend rooted at `app/frontend/src/App.jsx`. Their live deployment and current service ownership are `UNKNOWN`.

## Authority

Checked-in code establishes capability. The V7 data-health status source is `COMMITTED_NOT_DEPLOYED` in WSL development main. Deployment requires timestamped runtime or platform evidence; live revision remains `UNKNOWN`.

## Inputs

Published model/portfolio artifacts, backend configuration, API contracts, and deployment configuration.

## Outputs

API responses and user-facing visualizations only when a verified publication/deployment path exists.

## Current Implementation

The current tree exposes legacy application entry points and an additive read-only `GET /api/v7/status` route with `/v7/status` page. It reads a versioned local health summary and projects only public state, decision, identifier, timestamp and counts. It does not publish predictions or establish a deployed V7 UI. The production audit separately proposes atomic publication and a V7 paper/shadow surface.

## Branch-local reference page candidate — 2026-12-01

The assigned `builder_frontend_reference` worktree adds `/reference` and a Home entry, consuming only the public `live-results/data/reference` schema v2 files. Status precedes ranking admission; latest/date/daily consistency checks reject mismatches. Paper NAV, benchmark, holdings and trades remain simulation evidence. Legacy sections remain reachable with the 2026-08-24 stopped-update notice. The frontend embeds only public calendar names/hashes/closure dates for 2026–2027; unknown calendar identity fails closed for freshness. Temporary closures and observed makeup sessions are not available in the public bundle.

This is `UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`, with local build, offline checks and HTTP preview evidence only. Browser interaction remains unverified because installed Chromium lacks a system library. No backend, runtime observation, production authority or deployment changed. See [candidate report](../../reports/frontend_reference_page_20261201.md).

## Evidence Classes

- Checked-in route/component: implementation capability.
- Contract/integration test: interface evidence.
- Timestamped endpoint/platform observation: deployment evidence.
- Untracked local file: candidate only.

## Current vs Legacy / Research

Existing app code must not automatically display corrected V7 research output. A future V7 paper UI needs explicit artifact admission, atomic publication, freshness, and failure-state semantics.

## Invariants

- Displayed evidence class and freshness must be explicit.
- Partial publication must not appear complete.
- UI state must not silently promote research artifacts.
- Deployment claims require runtime evidence.

## Known Limitations

API/UI live status, hosting, authentication and deployed V7 integration remain unknown. The local status page has no verified live freshness observation.

## Do Not Use / Do Not Mix

- Do not cite committed development source as deployed functionality.
- Do not expose simulated labels as verified/tradable signals.
- Do not infer deployment from local dev configuration.

## Important Paths

- Backend: `app/backend/main.py`
- V7 status API: `app/backend/routers/v7.py`
- Frontend: `app/frontend/src/App.jsx`
- V7 status page/contract: `app/frontend/src/pages/V7Status.jsx`, `app/frontend/src/api/v7Contract.mjs`
- Target architecture: `docs/production-system-architecture-audit@9efed7b`

## Related Domains

[Production](Production.md), [Operations](Operations.md), [Portfolio](Portfolio.md), [Research](Research.md)

## Update Triggers

Update after route/schema changes, merged V7 UI work, deployment verification, or publication/freshness contract changes.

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

## H1 Portfolio History local fixture view — 2026-10-21

Existing React app opt-in route `/v7/portfolio-history` with
`VITE_V7_PORTFOLIO_HISTORY=1`; same-origin pinned read-only API, no external
API URL for this view. Displays exact engine NAV/cash/positions/pending/cost/events,
fixture identity and STOP/not-admitted banner. Chart is explicitly approximate;
weights remain undefined, no invented financial metric. Real Chrome desktop/mobile
and keyboard accepted; [evidence](../../research/v7/portfolio-history-evidence.json).
UNMERGED / NOT_DEPLOYED. [Local launch](../../reports/v7_portfolio_history_acceptance.md).

## Current UX direction — 2026-10-21

Human approved default dashboard / advanced research mode for the fixture history
page only. UX-01–04 completed and verified on `development/v7-portfolio-ux`,
UNMERGED / NOT_DEPLOYED; Human UX Product Slice Review pending.
[Scope and design](../../reports/v7_portfolio_ux_acceptance.md).
Formatting is presentation-only; exact source Decimal and backend contracts remain
authoritative. Project-local pinned frontend skills do not override this boundary.

### Final closure — 2026-10-21

Human accepted the dual-mode direction; authorized timeline visibility and clearer
observable-state explanations only. Both are COMPLETED_VERIFIED from `1553a59`
on the same UX candidate; [closure evidence](../../research/v7/portfolio-ux-closure-evidence.json).
Timeline updates only its own scroll position and retains focus; page-specific scroll
anchoring is disabled to prevent description-height changes shifting the page.
General mode remains mobile usable; advanced mobile received basic smoke only.
No numeric/API/backend change. AI should use existing structured API/JSON.
Engineering recommends UX closure; final Human review and separate H0/H2 remain pending.

### Late-font visibility correction — 2026-10-21

Human accepted the limited UX direction; the later H0 preflight nevertheless found
font-driven selected-row clipping at fixed6c894794. New isolated font repair observes
all `li` dimensions using the same ResizeObserver/cleanup, because earlier rows can
move the selected row while the fixed-height scrollport remains unchanged.
No fixed delay, visibility retry, CSS masking, data/numeric/API or design change.
True Chrome held/released existing fonts verifies geometry, selection, focus and page
position; [evidence](../../research/v7/portfolio-font-visibility-evidence.json).
Original Required finding resolved; engineering H0 GO only, new candidate SHA still
requires Human approval. No main merge/H2/deployment; mobile advanced basic smoke only.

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

## Run status integer counts — 2026-11-13

Human-authorized adoption from `feat/run-status-count-validation` is
LOCAL_MAIN_INTEGRATED / NOT_DEPLOYED at `e06fb256211f21612a25af4b10f709a756540d32`
via fast-forward. `formatRunCount` accepts only numbers satisfying
`Number.isInteger(value) && value >= 0`. Zero and zh-TW grouping are preserved;
negative/fractional/non-finite/non-numeric values display `—`, without coercion.
Source and regression tests remain in `app/frontend/src/components/runStatusSummary.mjs`
and `runStatusSummary.test.mjs`; four Node test files pass 28/28 via
`node --test --test-isolation=none`. This is presentation-only engineering evidence.
Backend schemas, source counts, publication decisions and runtime authority are unchanged.
See [adoption state](../00_Project_Map/Current_State.md#run-status-count-patch-adoption--2026-11-13).
