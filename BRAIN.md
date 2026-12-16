# AWO (Agentic Workflow Optimizer) v2.1 — SYSTEM BRAIN & SINGLE SOURCE OF TRUTH

> **LAST UPDATED**: 2026-12-17
> **VERSION**: `2.1.5` (Engine 4 Arch 5: Universal Polyglot Prompt Optimization, TextGrad Upstream Credit Attribution, KV+Decode Economics & GEPA Anti-Overfit Evolution)
> **VERIFIED STATUS**: `tests_awo`: **86 passed** | `Target-MAS-Dataset-main/tests`: non-CrewAI subset **193 passed** (10 env/offline-API/subproc failures; 5 CrewAI collection exclusions) | Frontend (`tsc --noEmit`, `vitest`, `vite build`): **4 test files / 10 tests passed** | `awo/`: **111 `.py` files, max 347L (`<= 350L`)**
> **MAINTAINER PROTOCOL**: Mandatory session onboarding & auto-update register for every AI coding agent working on this repository.

---

## MANDATORY AGENT DIRECTIVE (STRICT PROTOCOL)

1. **READ THIS FILE FIRST**: Before proposing or applying edits in any session on this codebase, read `BRAIN.md` completely so architectural boundaries, isolation rules, schemas, and resolved pitfalls are respected.
2. **PROVIDER ISOLATION INVARIANT (NON-NEGOTIABLE)**:
   - **Optimizer, Evaluators & TypeSafe JEV Layer** (`awo/` + `Target-MAS-Dataset-main/optimization_agent/` + `Target-MAS-Dataset-main/api/routes/enterprise.py`): Uses **Hybrid Gemini + OpenRouter/JEV** (`GeminiProvider` via `GEMINI_API_KEY`/`GOOGLE_API_KEY` + OpenRouter `typesafe/jev-1.14` fast-pass, OR `OpenRouterProvider` via `OPENROUTER_API_KEY` throughput routing; `GroqConsolidationClient` fallback preserved only when unconfigured or explicitly injected in unit tests).
   - **Target MAS Dataset Agents & Sandbox Execution** (`Target-MAS-Dataset-main/Agents/*`, `Target-MAS-Dataset-main/common/*`, `Target-MAS-Dataset-main/main.py`, `Target-MAS-Dataset-main/optimization_agent/sandbox/runtime/runner.py`): Strictly isolated on **Groq** (`GROQ_API_KEY_1..20` / `create_target_agent_provider()`). **NEVER** inject `OPENROUTER_API_KEY` or `GEMINI_API_KEY` into `Target-MAS-Dataset-main/Agents/`, `Target-MAS-Dataset-main/common/`, or `sandbox/runtime/runner.py`.
3. **FRAMEWORK-FREE `awo/` CORE INVARIANT**: Zero `crewai`, `langgraph`, `litellm`, or PyTorch imports are allowed inside `awo/` (enforced by `tests_awo/test_providers_and_engine.py::test_zero_legacy_framework_imports_in_awo`).
4. **MODULARITY & HYGIENE INVARIANT**: Every `.py` file under `awo/` MUST remain **<= 350 lines** with **0 unused top-level imports**. Never leak raw API keys (`sk-or-v1-...`, `gsk_...`, Bearer tokens) in code, tests, docs, HTTP responses, or `ActivityLog`.
5. **PROTECTED BENCHMARK BASELINE ARTIFACT**: Never overwrite or mutate `Target-MAS-Dataset-main/reports/recruitment_screening_optimization_report.json` (verified SHA-256: `5B1826AD5481EEFB1E2BE8E9AE74AB5E6BCA9BE613FD0A86E5B37269CDD26AC2`).
6. **WINDOWS SHELL COMPATIBILITY**: Workspace runs on Windows PowerShell 5.1 — use `;` (not `&&` / `||`) and invoke Python with `.\.venv\Scripts\python.exe`.
7. **SESSION END UPDATE**: Any structural edit, new module, route change, or bug fix MUST update the corresponding sections and Section 9 Evolution Log of `BRAIN.md`.

---

## Table of Contents

- [1. High-Level System Architecture, Walkthrough & Data Flow](#1-high-level-system-architecture-walkthrough--data-flow)
  - [Provider Isolation Matrix](#provider-isolation-matrix)
  - [End-to-End User Walkthrough (Frontend -> Backend -> 2D Pixel Office)](#end-to-end-user-walkthrough-frontend---backend---2d-pixel-office)
- [2. Architectural Decisions & Tradeoffs (ADRs)](#2-architectural-decisions--tradeoffs-adrs)
- [3. Complete Project File Inventory](#3-complete-project-file-inventory)
- [4. Core Algorithms, Formulas & Guardrails (Plain-English Deep Dive)](#4-core-algorithms-formulas--guardrails-plain-english-deep-dive)
  - [4.1 Universal Ingestion, Framework Compatibility Matrix & Trace Synthesis (`awo/drop_in.py`, `awo/ingestion/*`)](#41-universal-ingestion-framework-compatibility-matrix--trace-synthesis-awodrop_inpy-awoingestion)
  - [4.2 Token-Minimal Indexing, Budget Packing & Sandboxed Data Analyst (`awo/indexing/*`, `awo/analyst/*`)](#42-token-minimal-indexing-budget-packing--sandboxed-data-analyst-awoindexing-awoanalyst)
  - [4.3 The 7 Optimization Engines (Exact Algorithms, Constants, Guardrails & Worked Examples)](#43-the-7-optimization-engines-exact-algorithms-constants-guardrails--worked-examples)
  - [4.4 Cross-Engine Conflict Resolution & Pareto Frontier (`awo/optimizers/orchestrator.py`)](#44-cross-engine-conflict-resolution--pareto-frontier-awooptimizersorchestratorpy)
  - [4.5 Lossless AST Codemods (`awo/codemods/python_codemod.py`, `awo/codemods/ts_codemod.py`)](#45-lossless-ast-codemods-awocodemodspython_codemodpy-awocodemodsts_codemodpy)
  - [4.6 4-Tier Behavioral Equivalence Gate, Clopper-Pearson & Clustered Bootstrap (`awo/evaluation/gate.py`, `awo/evaluation/equivalence.py`)](#46-4-tier-behavioral-equivalence-gate-clopper-pearson--clustered-bootstrap-awoevaluationgatepy-awoevaluationequivalencepy)
  - [4.7 Runtime Proxy, Two-Tier Semantic Cache, Pools & SHA-256 Ledger](#47-runtime-proxy-two-tier-semantic-cache-pools--sha-256-ledger)
  - [4.8 Dynamic Scaling & Honest Practical Limits](#48-dynamic-scaling--honest-practical-limits)
  - [4.9 Target-MAS 5-Dimension Discovery (`Target-MAS-Dataset-main/optimization_agent/`)](#49-target-mas-5-dimension-discovery-target-mas-dataset-mainoptimization_agent)
  - [4.10 Complete SQLite WAL Schema Reference](#410-complete-sqlite-wal-schema-reference)
  - [4.11 Research-to-Code Citation Matrix](#411-research-to-code-citation-matrix)
- [5. API, WebSocket, MCP & CLI Contracts](#5-api-websocket-mcp--cli-contracts)
- [6. Configuration, Environment Variables & Security Controls](#6-configuration-environment-variables--security-controls)
- [7. Known Gotchas & Defensive Coding Rules](#7-known-gotchas--defensive-coding-rules)
- [8. Execution, Demo & Verification Playbook](#8-execution-demo--verification-playbook)
- [9. Chronological Evolution Log](#9-chronological-evolution-log)

---

## 1. High-Level System Architecture, Walkthrough & Data Flow

The repository unites two tightly decoupled layers:
1. **`awo/` — Universal Production Optimization Platform (v2.1)**: Framework-agnostic core accepting arbitrary repos, `.zip` archives, Jupyter notebooks, polyglot codebases, prompt templates, or raw trace exports with zero required directory structure.
2. **`Target-MAS-Dataset-main/` — Enterprise UI, API Server, 11 Benchmark Multi-Agent Systems & Sandbox Verification Suite**: Hosts the FastAPI + WebSocket backend (`api/`), React + PixiJS visual workplace (`frontend/`), TraceProfiler AST/evidence pipeline (`ingestion/`, `evidence_aggregation/`, `mcp_server/`), 5-dimension LangGraph optimizer (`optimization_agent/`), and 11 isolated CrewAI benchmark MAS workflows (`Agents/*`).

```
   +-----------------------------------------------------------------------+
   |                 3 VISUAL & ENTERPRISE ACCESS CHANNELS                 |
   |  [Option 1] Drop UI / REST / CLI    [Option 2] External Coding Agent  |
   |  Files, Folders, .zip, .ipynb,      SKILL.md + `awo mcp` (Antigravity,|
   |  Prompts, OTel/CSV/JSONL Traces     Cursor, Claude Code, Windsurf)    |
   |  -> POST /api/v2/drop[/upload]      -> awo_optimize_anything /        |
   |  -> awo drop / optimize_anything       awo_scan_repo / awo_query_traces|
   |                                                                       |
   |  [Option 3] 1-Line Live Proxy API + GitHub PR Bot                     |
   |  OPENAI_BASE_URL=http://.../api/v2/proxy/v1 (or `awo proxy :8100`)    |
   +-----------------------------------+-----------------------------------+
                                       |
                                       v
   +-----------------------------------------------------------------------+
   |              INGESTION, GRAPH IR & TOKEN-MINIMAL INDEXING             |
   |  PolyglotCodeAnalyzer (.py, .ipynb, .ts/.js, Go/Java/RS/etc., YAML/   |
   |  TOML/MD/Jinja prompts) + Safe ZIP Unpacker + Generic Trace Synthesis  |
   |  -> TraceIndex (SQLite WAL 6 tables) + HybridSearchIndex (Symbol+TFIDF|
   |  -> TraceAnalyst (11 zero-token recipes + AST-whitelisted Pandas QA)  |
   |  -> budget_packer (diff-only JSON, statistical profiles, deduped sys) |
   +-----------------------------------+-----------------------------------+
                                       |
                                       v
   +-----------------------------------------------------------------------+
   |         7-ENGINE PARETO OPTIMIZER, CODEMODS & EQUIVALENCE GATE        |
   |  1. Caching (prefix + vCache sweep)    5. Topology (rule + DP +       |
   |  2. Model Routing (Arch-5 Live Catalog    AgentPrune spatial/rounds)  |
   |     + 0-Flip Tournament + Hysteresis)  6. Handoff (nested JSONPath)   |
   |  3. Parallelization (Arch-6 Tarjan +   7. Deep Context-Bloat (6-lens  |
   |     Bernstein + CPM + Intra + Spec)       fixed-point + JEV/Gemini)   |
   |  4. Prompt Opt (Trace-Guided GEPA)                                    |
   |  -> OptimizationOrchestrator (conflict resolution + Pareto frontier)  |
   |  -> LibCST / TS Lossless Codemods -> IsolatedCodeSandbox ->           |
   |     VerificationGate (T0 Syntax -> T1 0 Decision Flips -> T2 Cos ->   |
   |     T3 Swap-Consistent Diff Judge + Paired Bootstrap 95% CI)          |
   +-----------------------------------+-----------------------------------+
                                       |
              +------------------------+------------------------+
              v                                                 v
   +-------------------------+                       +-------------------------+
   | SHA-256 SavingsLedger   |                       | WAL ActivityLog &       |
   | Immutable hash-chained  |                       | SessionStore ->         |
   | USD savings & 20%       |                       | /api/v2/sessions* &     |
   | gain-share invoicing    |                       | WS /ws/enterprise ->    |
   +-------------------------+                       | 2D Dynamic Pixel Office |
                                                     +-------------------------+
```

### Provider Isolation Matrix

| Component Layer | Active Provider | Catalog / Models | Credential Source |
| :--- | :--- | :--- | :--- |
| **`awo/` Platform Core, Proxy, Judges, Engine 7, `TraceAnalyst`, `PRLinter`** | **Hybrid Gemini** (GCP credits) or **OpenRouter** (`groq` fallback only if explicitly requested) | Gemini: `gemini-2.5-flash`, `gemini-2.5-flash-lite`; OpenRouter: `openai/gpt-oss-120b` (reasoning), `openai/gpt-oss-20b` (fast), `openai/gpt-4.1-mini`, `google/gemini-2.5-flash-lite` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` & `OPENROUTER_API_KEY` |
| **Model Selection & Engine 7 JEV Fast-Pass** | **OpenRouter-first** -> direct TypeSafe fallback | `typesafe/jev-1.14` (`https://openrouter.ai/api/v1/systemone`) | `OPENROUTER_API_KEY` (fallback `TYPESAFE_API_KEY`) |
| **`Target-MAS-Dataset-main/optimization_agent/*` Judges & Combiners** | **OpenRouter** (`OptimizerLLMClient`, SQLite SHA-256 cached; `GroqConsolidationClient` kept only for explicit test mocks) | `openrouter_fast_model` / `openrouter_reasoning_model` | `OPENROUTER_API_KEY` |
| **`Target-MAS-Dataset-main/Agents/*`, `common/*`, `sandbox/runtime/runner.py`** | **Groq 20-Key Pool** (strictly isolated) | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3-32b` (replay/target execution) | `GROQ_API_KEY_1..20` via `create_target_agent_provider()` / `GroqKeyManager` |

### End-to-End User Walkthrough (Frontend -> Backend -> 2D Pixel Office)

To see how every piece connects in production, follow a customer bringing a real **5-agent `acme_invoice_pipeline` (`100,000` runs/month)** written with plain OpenAI SDK (`openai/gpt-oss-120b`):
1. **`intake_parser`**: Extracts `vendor`, `amount`, `currency`, `raw_ocr_dump` (6 KB blob), `debug_trace` from raw PDF text. System prompt begins with `"Today is {current_date}. Please ensure that you carefully extract valid JSON..."` (`180` tokens).
2. **`amount_threshold_check`**: Evaluates `"If amount >= 10000 apply rule-based threshold check and return boolean flag"` (~`40` completion tokens, `0.95` determinism).
3. **`po_matcher`**: Pure step consuming `["vendor", "amount"]` (no dependency on `tax_validator`, `1200 ms`).
4. **`tax_validator`**: Pure step consuming `["vendor", "amount", "currency"]` (no dependency on `po_matcher`, `1100 ms`).
5. **`compliance_approver`**: Final validation gate (`is_validation_gate=True`) returning `{"decision": "APPROVE", "risk_score": 0.12}`.

#### Step 0: Opening the App (Boot, Auth & Clean Empty State)
1. **Boot (`App.tsx` -> `workplaceStore.ts`):** On load, `initialize()` calls `GET /api/v2/sessions` (never `/api/workflows`) and opens `WS /ws/enterprise` (using `VITE_API_BASE_URL` via `apiConfig.ts`). On Render free tier, external keep-alive crons ping `GET /health` every 15 min without auth (`200 OK`).
2. **Optional Hosted Unlock:** If `AWO_API_KEY` is configured on the server, `GET /api/v2/sessions` returns `401` and `App.tsx` opens the top **AWO_API_KEY Unlock Bar** (saved in `sessionStorage`), reconnecting both REST and WebSocket (`?api_key=...`).
3. **Zero-Hardcode Empty State (`OfficePage.tsx` & `Header.tsx`):** Before any codebase is submitted, the header shows `Codebase: No codebase analyzed yet` and **Office** shows 3 clickable onboarding cards instead of dummy benchmark datasets.

#### Journey A — Option 1: Drop Anything UI / Upload / CLI
1. In **Enterprise AWO v2 -> Option 1**, user drops `acme_invoice_pipeline.zip` (`pipeline.py` + optional `traces.jsonl`), picks catalog (`OpenRouter`), sets `Monthly Runs = 100000`, and clicks **Run Drop-Anything Optimization**.
2. `POST /api/v2/drop/upload` (`Target-MAS-Dataset-main/api/routes/enterprise.py`) unpacks via `extract_uploaded_files()` (zip-slip/binary/500-file/25 MB guarded), infers `workflow_id="acme_invoice_pipeline"`, and awaits `AWOOptimizer.optimize_async()` (`awo/drop_in.py`).
3. Six visual pipeline stages emit live progress rows to `ActivityLog` (`awo_activity_events`), updating `LivePipelineStream.tsx` over `WS /ws/enterprise`: `ingest` -> `graph` (AST + `ast_forensics` + stats) -> `index` (`TraceIndex` 6 SQLite tables incl. `span_context_stats`) -> `analyst` (`TraceAnalyst` 11 zero-token recipes) -> `optimize` (all 7 Pareto engines + fixed-point Engine 7 `context_audit`) -> `diffs` (LibCST unified diffs + `PRLinter` Markdown).
4. `save_dynamic_session()` writes the session + `context_audit` + `context_audit_markdown` into `awo_sessions` (`source="drop_ui"`) and broadcasts `stage="session_updated"`. `workplaceStore` auto-loads `GET /api/v2/sessions/{id}`, so clicking **`View in 2D Office ->`** immediately renders all 5 agents, edges, diffs, 7 interactive lenses (incl. `7. Context Bloat`), and the `Deep Context Audit` viewer tab.

#### Journey B — Option 2: External Coding Agent (`SKILL.md` + Remote HTTPS `/mcp` or Local `awo mcp`)
1. Developer downloads `skills/awo-optimize/SKILL.md` and pastes either the **Remote Hosted MCP** JSON (`https://<api>/mcp` with Bearer key — zero local install) or **Local Stdio MCP** JSON (`python -m awo mcp` sharing `.awo_data/awo.sqlite3`) into Antigravity / Cursor / Claude Code / Windsurf.
2. In their IDE, the developer asks their coding agent to optimize `acme_invoice_pipeline/`:
   - **Phase 1 — Read-Only Discovery (`awo_begin_optimization` -> `awo_submit_observation`):** Coding agent inspects code structure (ignoring secrets) and submits `DiscoverySubmission` (`agents`, `edges`, `tools`, `io_operations`, inputs/outputs); AWO initializes an `[MCP]` session synced live to the 2D Office.
   - **Phase 2 / 2b — Zero-Raw-Trace Local Probe & Conditional Fetch:** Coding agent executes `CONTEXT_FORENSIC_PROBE_SNIPPET` locally to compute numeric latency percentiles, token counts, byte-level LCP estimates, 6-bucket totals, turn noise, duplicate retries, and branch utilization — never uploading raw traces — and conditionally fetches full prompts for high-spend steps (`Phase 2b`).
   - **Phase 3 — Sandboxed Wave Execution:** AWO synthesizes an opaque client-executable plan (Wave 1: `data_handoff`/`parallelization`/`topology`/`context_bloat`; Wave 2: routing/prompt/caching) scrubbed by `FORBIDDEN_IP_TERMS`, requiring `main_repo_untouched == True` inside `.awo_sandbox/<sid>`.
   - **Phase 4 — 4-Tier Statistical Gate:** Coding agent runs side-by-side baseline vs. sandbox comparisons and submits `samples`. `VerificationGate` verifies 0 decision flips (`APPROVE` cannot flip to `REJECT`), persists savings to `SavingsLedger` + `SessionStore`, and flips the Office badge to `4-TIER PASSED` (or issues an opaque `PHASE_3_REMEDIATE` hint). Legacy `awo_scan_repo` / `awo_optimize_anything` tools remain opt-in via `AWO_ENABLE_LEGACY_MCP_TOOLS=1`.

#### Journey C — Option 3: 1-Line Live Optimization Proxy & GitHub PR Bot
1. **Production SDK Proxy (`POST /api/v2/proxy/v1/chat/completions` or `awo proxy`):** App sets `base_url="https://<api>/api/v2/proxy/v1"` + optional `X-AWO-Workflow` & `X-AWO-Agent` headers (or uses the UI Dry-Run Playground):
   - **Call #1 (MISS -> Complexity Route):** `TwoTierSemanticCache` misses; `_choose_routed_model` sees simple JSON extraction and downgrades `openai/gpt-oss-120b` -> fast tier (`openai/gpt-4.1-nano` / `openai/gpt-oss-20b`), returning `X-AWO-Cache: MISS`, `X-AWO-Model-Routed`, `X-AWO-Saved-USD`. `record_proxy_session_call()` upserts the live agent node in `awo_sessions` and pulses the agent sprite in the 2D Office.
   - **Call #2 (HIT -> Zero Upstream Spend):** Exact SHA-256 or TF-IDF (`>= 0.92`) semantic cache matches in `~0.5ms`, returning `X-AWO-Cache: HIT-exact` at zero upstream token cost, logging a hash-chained row into `SavingsLedger`, and popping a `CACHE -100%` pill above that desk.
2. **Continuous CI PR Linter (`POST /api/v2/pr-lint`):** Scans PR diffs with `PRLinter`, emits a quantified Markdown cost/latency comment, and saves a `[GITHUB_PR]` session visible in the Office.

#### What Each Frontend Tab Renders Dynamically
| Tab | Dynamic Behavior Powered by `dynamic_workplace_service.py` |
| :--- | :--- |
| **Office** (`OfficePage.tsx`) | Header dropdown selects any `[DROP]`, `[MCP]`, `[PROXY]`, or `[GITHUB_PR]` session + delete button; 4 KPI cards; **7 Interactive Lenses** (`All Optimized`, `Baseline Graph`, `1. Data Handoff`, `2. Parallelization`, `3. Model Routing`, `4. Topology / Merge`, `5. Prompt Opt.`, `6. Caching / KV`, `7. Context Bloat`); Split Before/After canvas; Trace Simulation bar; clickable `AgentInspector`; `ActivityFeed`. |
| **Enterprise AWO v2** (`EnterprisePage.tsx`) | Live OpenRouter vs. isolated Groq pool status, immutable SHA-256 `SavingsLedger` + 20% gain-share invoice, interactive controls for all 3 Options, and 6-stage `LivePipelineStream`. |
| **Experiments** (`ExperimentsPage.tsx`) | **Human Gate Approval** (`POST /api/v2/sessions/{id}/approve`) to toggle approved candidates live in the Office + full unified codemod diff viewer. |
| **Quality Lab** (`QualityLabPage.tsx`) | 3/4-Layer Equivalence table (`L1 Struct/Decision`, `L2 Semantic Cosine`, `L3 LLM Judge`, `Decision Flips`), separate judge cost tracking, and Before vs. After sample inspection. |
| **Performance Review** (`PerformanceReviewPage.tsx`) | Non-dominated Pareto frontier (`weighted_scoring_used: false`) + Latency, Token, and USD Cost comparison charts and matrix. |
| **Reports** (`ReportsPage.tsx`) | Auto-generated Markdown optimization audit report, 8-section **Deep Context Audit** viewer tab (Engine 7 JSON + Markdown), full Raw JSON bundle, and 1-click Copy. |

---

## 2. Architectural Decisions & Tradeoffs (ADRs)

| ID | Decision | Rationale & Mechanism | Alternatives Rejected / Tradeoff |
| :--- | :--- | :--- | :--- |
| **ADR-01** | **Zero-Framework `awo/` Core** | Built natively on `asyncio`, `httpx`, `pydantic`, `libcst`, `sqlite3`, and `mcp`. Gives deterministic concurrency waves, lossless AST transforms, predictable memory, and zero upstream breaking upgrades. | Reusing `crewai` or `langgraph` inside `awo/` adds dependency bloat, implicit state mutation, and framework lock-in. |
| **ADR-02** | **Strict OpenRouter Optimizer vs. Groq Target Agent Isolation** | Optimization intelligence, semantic judges, prompt rewriters, and JEV run over OpenRouter (`OPENROUTER_API_KEY`) while the 11 benchmark MAS systems run strictly over Groq (`GROQ_API_KEY_1..20`). Prevents benchmark contamination and decouples target runtime budgets from meta-optimizer billing. | Sharing one API key pool risks benchmark rate-limit interference and mixed cost accounting. |
| **ADR-03** | **Token-Minimal Indexing & Sandboxed Python Analyst (`TraceAnalyst`) vs. Raw Trace Dumps** | Raw traces, nested handoff payloads, and unindexed repos explode input token costs. Instead, ingestion writes normalized SQLite tables (`TraceIndex` 6 tables) + TF-IDF search (`HybridSearchIndex`); `TraceAnalyst` computes 11 deterministic zero-token recipes (6 core + 5 Engine 7) and AST-whitelisted Pandas code; `budget_packer` sends only field statistics, deduplicated shared prompt clauses, and key-level diffs. | Truncating raw JSON blindly loses rare failure tails and wastes 70–95% of judge tokens on unchanged boilerplate fields. |
| **ADR-04** | **Structure-Free "Drop Anything" Ingestion** | Real enterprise repos lack `workflow.json` or TraceProfiler folders. `AWOOptimizer` accepts arbitrary dirs, single scripts, `.zip` archives, `.ipynb` notebooks, `.ts/.js/.jsx/.cjs`, `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`, `.yaml/.toml/.md/.prompt/.jinja`, or trace-only CSV/JSONL/OTel/arbitrary JSON files (`synthesize_graph_from_traces`). | Requiring curated repo layouts fails on real customer drops and blocks instant demos. |
| **ADR-05** | **3-Option Visual Distribution Architecture** | Supports every customer trust boundary: **Option 1** (Drop UI / Multipart Upload + Data Analyst), **Option 2** (BYO AI Coding Agent via `SKILL.md` + `awo mcp` so proprietary code never leaves their machine), **Option 3** (1-line Proxy `OPENAI_BASE_URL` + GitHub PR Bot). | Upload-only SaaS fails enterprise security reviews where source code cannot leave customer networks. |
| **ADR-06** | **Cross-Process SQLite WAL `ActivityLog` + `/ws/enterprise`** | `awo mcp` runs over stdio in a separate IDE subprocess, CLI runs in terminals, and UI uploads hit FastAPI. Writing telemetry into WAL-mode SQLite (`awo_activity_events`) lets FastAPI tail `since_id` every `0.35s` and stream all sources live to `EnterprisePage.tsx` with `explicit_project_root` isolating unit-test runs into `tmp_path`. | In-memory Python `EventBus` queues cannot observe external `awo mcp` or CLI subprocess runs. |
| **ADR-07** | **Lossless LibCST / TS AST Codemods** | `python_codemod.py` rewrites call kwargs (`leave_Call`), raw HTTP JSON dict `"model"` keys (`leave_DictElement`), proxy `base_url` injection, and prompt literals (`leave_SimpleString`) while preserving every comment, docstring, and blank line, validating syntax via `ast.parse` and handling single-file drops. | LLM full-file rewrites risk subtle syntax damage, dropped comments, and hidden logic regressions. |
| **ADR-08** | **4-Tier Behavioral Equivalence Gate** | Cost savings without accuracy parity destroys trust. `VerificationGate` mandates Tier-0 valid JSON/schema (`>= 1.0`), Tier-1 canonical decision leaf parity (`0` decision flips allowed!), Tier-2 TF-IDF cosine (`>= 0.75`), optional swap-consistent Tier-3 diff judge (`>= 0.75`), and paired bootstrap 95% CIs before approving rollouts. | Embedding cosine alone misses single-token semantic flips (`APPROVE` -> `REJECT`). |
| **ADR-09** | **SHA-256 Hash-Chained `SavingsLedger`** | Every cached response, routed model, or pruned handoff appends an entry linking `prev_hash` -> `entry_hash` (`SHA-256`), enabling tamper-evident ROI verification and automated 20% gain-share invoicing. | Plain integer counters cannot withstand enterprise finance or procurement audits. |
| **ADR-10** | **Strict `<= 350`-Line Module Cap & Lazy Cross-Module Imports** | Keeps every file under `awo/` focused and maintainable (`max = 347L`). Moves shared helpers (`_try_parse_json`, `_flatten_canonical` inside `budget_packer.py` functions; `GroqConsolidationClient` inside `llm_client.py` factories) lazily to guarantee zero import cycles. | Monolithic files (`> 1000L`) and top-level cross-package cycles stall development and break isolated imports. |
| **ADR-11** | **Dynamic Zero-Hardcode 2D Pixel Office (`SessionStore` + `/api/v2/sessions*`)** | Frontend `Office` & Workplace tabs read exclusively from `/api/v2/sessions*` and auto-sync over `WS /ws/enterprise` whenever Drop UI, MCP tools (`awo_scan_repo`, `awo_optimize_anything`, `awo_verify_equivalence`), Live Proxy, or PR Linter analyze a codebase, with a 3-option empty state when none exist. Legacy `/api/workflows/*` routes remain untouched for backend tests. | Loading fixed `Target-MAS-Dataset-main/Agents/*` fixtures in the UI broke multi-tenant onboarding and masked live customer uploads/MCP/proxy streams. |
| **ADR-12** | **Stateful Black-Box MCP Instructor <-> Sandboxed Coding Agent Executor Loop** | Shifts repo/trace ingestion, local sandbox edits, and baseline-vs-sandbox execution onto the user's coding agent over MCP (`awo_begin_optimization`, `awo_submit_observation`, `awo_get_session_status`, `awo_abort_session`) using rotated `step_token`s in SQLite WAL (`awo_loop_sessions`). Keeps all 7 optimizer formulas, Pareto weights, and 4-Tier thresholds hidden server-side (`FORBIDDEN_IP_TERMS` guard) while mandating `main_repo_untouched == True` during optimization waves. Legacy upload tools are opt-in via `AWO_ENABLE_LEGACY_MCP_TOOLS=1`. | Reduces MCP server ingestion overhead and prevents proprietary algorithm leakage vs. one-shot uploader tools or server-initiated A2A/deprecated MCP sampling. |
| **ADR-13** | **Engine 7 Deterministic-First + KV Break-Even + Fixed-Point Convergence (`CausalPinLedger`)** | Splits deep context-bloat forensics into Layer A (0-token AST + byte LCP + 6-bucket utilization + cycle math), Layer B (hybrid Gemini/JEV strictly on `<= 2,400`-char compressed cards), KV-Cache break-even math (`tokens_stripped > invalidated_prefix * 0.75`), error-preserving deterministic observation masking (JetBrains *"The Complexity Trap"*), bounded 3-pass virtual projection (`idempotent_remaining_findings == 0`), and counterfactual Layer C auto-revert pinning. | Avoids LLM-dumping raw traces, prevents naive mid-prefix pruning from raising cached input bills, and stops blind error stripping that causes infinite retry loops. |
| **ADR-14** | **Hybrid GCP `GeminiProvider` + Single-Container Cloud Run Deployment** | Combines Google Gemini API credits (`GEMINI_API_KEY`/`GOOGLE_API_KEY`) with OpenRouter TypeSafe JEV (`typesafe/jev-1.14`) and serves both the Vite-built React Pixel Office SPA and FastAPI/MCP backend in one multi-stage container (`Dockerfile`, `$PORT=8080`, `AWO_FRONTEND_DIST_DIR`). | Avoids 2-service CORS/proxy complexity on Render/Cloud Run while letting optimization intelligence scale on GCP trial credits alongside Groq-isolated benchmark agents. |
| **ADR-15** | **Engine 2 Arch-5 Dual-Mode Universal Model Routing, Shadow Tournament & Hysteresis Pinning** | Replaces hardcoded catalogs/heuristics with live OpenRouter `/api/v1/models` + targeted `/endpoints` telemetry cached in SQLite (`24h` TTL) with `100ms`/`10 TPS` quantization (`catalog_hash`), hard capability/expiration filters (`14d` buffer), Pareto Top-`K=5` shortlist + optional JEV task-need classification, `N=15` stratified trace shadow tournament (`<= $0.15/node`, `0` decision flips, `p90 <= 1.15x`), closed-form 1-hop cascade (Dekoninck et al., ICML 2025), content-addressed WAL SQLite `awo_routing_pins` (`15%` hysteresis switch margin + `CI95_low > 0` vs. immediate deprecation/regression eviction), coupled Engine 7 -> Engine 2 orchestrator ordering, and `<5ms` `runtime_router.py` proxy cascade/failover. | Adds controlled SQLite state and tournament sample cap vs. zero-state regex routing, eliminating noisy latency churn, Prediction-Decision Mismatch, and double-counting with Engine 7 context stripping. |
| **ADR-16** | **Sprint 2 Research-Backed Engine 1/4/5/6/7 & Statistical Gate Upgrades** | Upgrades Engine 1 with causal entity-locked **vCache threshold sweeping** + Clopper-Pearson `<=5%` upper error certification (dropping safely to `exact_only` on decision flips); Engine 4 with **trace-guided GEPA** Pareto prompt evolution (`feedback_card`, schema compaction, failure guards, crossover); Engine 5 with **AgentPrune** spatial shortcut/zero-info edge pruning & converged temporal round capping; Engine 6 with recursive **nested JSONPath** dict/`[*]` projection; Engine 7 with **empirical lookback window $W^*$** (`>=95%` recall curve); and `VerificationGate` with pure-stdlib **Clopper-Pearson bounds** and **session-clustered paired bootstrap** (`scipy`-free). | Adds deterministic static/trace checks ahead of selective reflection and tightens statistical verification for small/clustered workloads without heavy dependencies. |
| **ADR-17** | **Engine 5 Arch-5 Flag-Free, Mathematically Idempotent Agent Consolidation (`1A–5A`)** | Replaces the old `k <= 3` DP window merger with **compiler SESE barrier decomposition** (`consolidation_barriers.py`), **full global Bellman DP** over all contiguous slices `[i..j]` (`consolidation_dp.py`), strictly associative **deterministic clause-union synthesis** (`polish_with_llm=False` default, opt-in bounded closure `max_closure_rounds=3`), **intrinsic safety ceilings** (`1A`: `60%` ctx / `16,000` abs cap / `8` tools / `16` external outputs / `8` cognitive objectives), **capability-dominant heterogeneous tier gating** (`2A`: upgrade to $\max\text{-tier}(S)$ iff exact catalog-priced $J(S) < \text{split}$), and **advisory LibCST/TS `consolidate_nodes` specs** (`4A`) executed by sandboxed MCP agents under 4-Tier Gate (`0` flips), while leaving `Target-MAS-Dataset-main/optimization_agent/consolidation/*` untouched (`5A`). Guarantees blind anonymized fixed-point convergence $f(f(G)) = f(G)$ with zero flags/comments/DB lookups. | Refuses money-losing `nano -> heavy` upgrades and avoids full-file AST graph rewriting inside LibCST for maximum multi-framework safety. |
| **ADR-18** | **Engine 4 Arch 5 Universal Polyglot Prompt Optimization, TextGrad Attribution & Grounded KV/Decode Economics** | Replaces brittle English regexes, hardcoded JSON-only checks, uncached prefix assumptions, and `tok_pct * 0.4` latency scaling with 5 modular stages: (1) 7-dialect `prompt_polyglot.py` slot/control extraction + ADK `instruction=` & CrewAI factory enrichment; (2) `prompt_invariants.py` semantic polarity (`PROHIBIT`/`REQUIRE`/`FORMAT_JSON`), numeric threshold, quoted enum, forbidden-capability & GEPA trace-entity anti-overfit guards (`check_anti_overfit_entities`) plus indented prose/bullet compaction; (3) `prompt_signals.py` zero-token multi-task failure mining + TextGrad backward upstream credit attribution (`MAX_CREDIT_HOPS_BOUND = 2`); (4) `prompt_economics.py` exact cached input (`CatalogSnapshot` / documented provider ratios) + decode verbosity cost/TTFT+TPOT math with CCoT/TALE small-model quantitative exclusions; and (5) decoupled Pareto GEPA + WAL `PromptReflectionLedger` (`awo_prompt_reflection_cache`), section-chunked reflection (`> 1,800` tokens), ASGI `run_coro_safely`, and external YAML/JSON/TOML/MD/Jinja patching (`prompt_file_patcher.py`). | Prevents synonym-lock false rejections, downstream blame blindness, 4x–10x KV cost overcounting, and multi-thousand-token reflection truncation without invented scoring weights. |

---

## 3. Complete Project File Inventory

### 3.1 Workspace Root, Skills, Deployment & Trace Datasets

| File / Directory | Lines | Role & Key Exports / Purpose |
| :--- | ---: | :--- |
| `.env` | ~63L | Gitignored local runtime secrets & provider config (`LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, `GROQ_API_KEY_1..20`). Never commit or print. |
| `.env.example` | — | Committed placeholder template documenting all OpenRouter, JEV, Groq pool, and AWO storage env vars. |
| `.gitignore` | — | Excludes `.env`, `.awo_data/`, `.venv/`, `node_modules/`, caches, build outputs, and sensitive runtime artifacts. |
| `pyproject.toml` | 48L | Package config defining `awo` (`console_scripts`: `awo = "awo.cli:main"`), core + Render runtime deps (`httpx`, `pydantic`, `libcst`, `fastapi`, `uvicorn`, `tiktoken`, `scikit-learn`, `numpy`, `mcp`, `pyyaml`, `python-multipart`, `pandas`, `python-dotenv`, `websockets`), Python `>=3.11`. |
| `requirements-render.txt` | 4L | Lean Render deployment requirements (`-e .`, `langgraph`, `requests`, `psutil`) keeping Python web service comfortably under 512 MB RAM. |
| `README.md` | — | Quickstart guide for AWO v2.1 3-option usage, CLI, MCP, proxy, and testing. |
| `render.yaml` | 46L | Full 2-service Render Blueprint: `awo-api` (Python web service with `/health`, `/api/v2/*`, `/mcp` HTTPS MCP, `/ws/enterprise`) + `agentic-workplace-demo` static site wired via `VITE_API_BASE_URL`. |
| `run_workplace.bat` | 41L | Windows launcher checking `.venv` & `npm install`, starting FastAPI (`:8000`) and Vite React UI (`:5173`). |
| `BRAIN.md` | — | This master engineering knowledge base & single source of truth. |
| `skills/awo-optimize/SKILL.md` | 43L | Attachable closed-loop Executor skill instructing coding agents to obey `awo_begin_optimization`/`awo_submit_observation` directives inside an isolated client sandbox without leaking secrets or touching the main codebase mid-loop. |
| `.dockerignore` | 20L | Excludes `.venv/`, `.env`, caches, `.awo_data/`, `node_modules/`, raw trace dumps, and SQLite DBs from Docker / Cloud Build context. |
| `Dockerfile` | 32L | Root GCP Cloud Run multi-stage Dockerfile (uses repo root as Docker build context for Cloud Run & `deploy/docker-compose.yml`). |
| `deploy/docker-compose.yml` | 36L | Docker services `awo-proxy` (`:8100`) and `awo-workplace-api` (`:8000`) built from root `Dockerfile` sharing `awo_data` volume. |
| `docs/PARALLELIZATION_RESEARCH_PACK.md` | 83L | Citation-verified academic & industry synthesis backing Engine 3 Arch 6 (Bernstein, Tarjan SCC, CPM/Amdahl, LLMCompiler, EvoC2F, PopPy, Teola/Ayo, Autellix, Speculative Actions, PASTE/B-PASTE, production concurrency & KV/rate-limit limits). |
| `docs/MODEL_ROUTING_RESEARCH_PACK.md` | 61L | Academic & production synthesis backing Engine 2 Arch 5 (FrugalGPT, AutoMix, RouteLLM, Dekoninck et al. Cascade Routing ICML 2025, UniRoute, GraphRouter/MasRouter/PaR, LLMRouterBench, OpenRouter `/models` + `/endpoints`, TypeSafe JEV, and determinism/hysteresis math). |
| `docs/SPRINT2_OPTIMIZER_UPGRADES_RESEARCH_PACK.md` | 34L | Citation-verified synthesis backing Sprint 2 upgrades across Engines 1, 4, 5, 6, 7 & Statistical Verification Gate (vCache, GEPA, AgentPrune, Nested JSONPath, `W*` lookback recall, Clopper-Pearson + Clustered Bootstrap). |
| `docs/AGENT_CONSOLIDATION_RESEARCH_PACK.md` | 76L | Research synthesis, legacy audit, Arch 1–5 matrix, formal Bellman fixed-point idempotency proof ($f(f(G))=f(G)$), and ADRs `1A–5A` for Engine 5 Arch-5 Agent Consolidation. |
| `docs/PROMPT_OPTIMIZATION_RESEARCH_PACK.md` | 68L | Citation-verified academic & industry synthesis backing Engine 4 Arch 5 (GEPA `arXiv:2507.19457`, MIPROv2, ProTeGi, PromptWizard, OPRO/EvoPrompt, TextGrad, Trace/OptoPrime, LongLLMLingua/LLMLingua-2, TALE/CCoT, KV+TTFT/TPOT physics). |
| `Ingestion_Traces_final/Ingestion_Traces/` | Dir | Recorded runtime execution traces across all 11 workflows (`contract_review`, `customer_support`, `expense_reimbursement`, `incident_triage`, `inventory_replenishment`, `invoice_processing`, `market_research`, `order_fulfillment_synthetic`, `procurement_supplier_selection`, `recruitment_screening`, `sales_lead_qualification`). |

### 3.2 Core Platform Package (`awo/` — 111 Python Files, All `<= 347` Lines)

#### Entrypoints, Configuration, IR & Engine
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/__init__.py` | 32L | Public SDK facade (`__version__ = "2.1.0"`): exports `AWOSettings`, `AWOOptimizer`, `optimize_anything`, `create_provider`, `create_target_agent_provider`, `AsyncDAGEngine`. |
| `awo/config.py` | 258L | `AWOSettings`, `mask_secret`, `scrub_secrets`, `discover_groq_key_entries`, `run_coro_safely`; Pydantic settings loading `.env`, honoring `AWO_SKIP_DOTENV=1`, Groq/Gemini/OpenRouter/JEV + `AWO_ROUTING_*` config. |
| `awo/drop_in.py` | 321L | `AWOOptimizer`, `optimize_anything`, `_extract_zip_safely`, `_looks_like_trace_json`; universal orchestrator running 6 visual pipeline stages + Engine 7 `context_audit` + Engine 2 `routing_audit` + `parallel_diagnostics` + `PRLinter` + `ActivityLog` + `SessionStore` sync. |
| `awo/cli.py` | 175L | `main`; 8 CLI subcommands: `scan`, `analyze`, `optimize`, `drop`, `query`, `proxy`, `savings`, `mcp`. |
| `awo/ir/__init__.py` | 47L | Exports canonical IR Pydantic models including Engine 3 parallel diagnostics models. |
| `awo/ir/models.py` | 233L | `ModelConfig`, `PromptTemplate`, `ToolSpec`, `AgentNode` (`purity_status`, `write_fields`, `state_reducers`), `DataEdge` (`observed_execution_order`), `WorkflowGraph`, `SpanRecord`, `ExecutionTrace`, `NodeTelemetryStats`, `WorkflowStats`, `OptimizationCandidate`, `OptimizationPlan` (`parallel_diagnostics`, `routing_audit`, `consolidation_plan`), `VerificationReport` (incl. `tier0_pass_ci95_low`, `decision_flip_rate_ci95_high`, `clustered_bootstrap_used`, `cluster_count`). |
| `awo/ir/parallel_models.py` | 83L | `PurityStatus`, `BernsteinConflict`, `IntraNodeParallelOpportunity`, `SpeculativeBranchFinding`, `ParallelRateLimitWarning`, `ParallelismDiagnostics`. |
| `awo/ir/context_models.py` | 229L | `TopologyFingerprint`, `PromptBucketBreakdown`, `PrefixCacheFinding`, `DeadContextFinding`, `TurnDecayFinding` (`optimal_window_w`, `window_recall_at_w`, `window_curve`), `RetryBlastFinding`, `BranchEntropyFinding`, `CodeGuardRecord`, `PromptRuleRecord`, `SemanticRuleVerdict`, `SemanticDeadContextVerdict`, `RemediationPrescription`, `CausalPinEntry`, `ConvergencePassSummary`, `DeepContextAuditReport`. |
| `awo/reports/context_audit.py` | 120L | `render_context_audit_markdown`, `build_context_audit_bundle`; secret-scrubbed 8-section Deep Context-Bloat Audit Report renderer. |
| `awo/engine/__init__.py` | 18L | Re-exports DAG engine, checkpoints, event bus, and activity telemetry. |
| `awo/engine/activity_log.py` | 201L | `ActivityLog`, `emit_activity`; cross-process SQLite WAL telemetry table `awo_activity_events` with automatic secret scrubbing & `since_id` tailing. |
| `awo/engine/session_store.py` | 301L | `SessionStore`, `compact_traces_for_session`, `save_dynamic_session`, `record_proxy_session_call`, `attach_verification_to_session`; WAL SQLite store (`awo_sessions`) persisting latest analyzed codebases across Drop, MCP, Proxy & PR Bot and emitting `"session_updated"` WS sync events. |
| `awo/engine/dag.py` | 189L | `AsyncDAGEngine`, `DAGNode`, `DAGCycleError`; zero-framework topological parallel wave execution with HITL pause/resume checkpoints. |
| `awo/engine/events.py` | 80L | `EngineEvent`, `EventBus`; async secret-scrubbing pub/sub event emitter. |
| `awo/engine/state.py` | 109L | `CheckpointStore`, `WorkflowRunState`; SQLite-persisted DAG pause/resume checkpoints. |

#### Ingestion, Correlation, Indexing & Data Analyst
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/ingestion/__init__.py` | 24L | Exports polyglot analyzer, trace collectors, generic synthesis, and correlator. |
| `awo/ingestion/code_analyzer.py` | 219L | `PolyglotCodeAnalyzer`, `_scan_ipynb_file`; coordinates `.py`, `.ipynb`, `.ts/.js`, prompts, polyglot code, `enrich_graph_with_ast_forensics`, and `enrich_graph_with_parallel_forensics`. |
| `awo/ingestion/ast_forensics.py` | 323L | Polyglot Py/TS AST forensics: extracts Pydantic/Zod/`try-except` code guards, memory compactor bounds (`max_turns`, `trigger_tokens`), cache wiring, dynamic-before-static prefix breakpoints, retry loops, blind validators, brittle exhaustion fallbacks, and imperative prompt rules. |
| `awo/ingestion/intra_node_forensics.py` | 223L | `scan_intra_node_python`; AST intra-node detector for sequential `for`/`async for` loops (with loop-carried RAW/WAR & self-accumulating guard), HTTP-only adjacent independent I/O, post-response logging/audit offload, and nested thread/process pool multiplication. |
| `awo/ingestion/parallel_forensics.py` | 286L | `enrich_graph_with_parallel_forensics`; extracts `Annotated[..., reducer]` metadata, shared-state vs plain-local writes across module + `ClassDef` methods, exact framework ctor skip, `open(..., "w")` write check, Google ADK `SequentialAgent`/`ParallelAgent` (`parallel_branch` edges)/`LoopAgent` wiring, sequential call order, and 3-state purity. |
| `awo/ingestion/timestamp_utils.py` | 99L | `parse_timestamp_ns`, `resolve_span_interval_ns`, `compute_interval_overlap_ratio`; shared interval parser and concurrency overlap detector across OTel, Proxy, and generic traces. |
| `awo/ingestion/prompt_polyglot.py` | 318L | 7-dialect `extract_polyglot_slots`, `extract_polyglot_slot_names`, `first_dynamic_slot_offset`, const/concat/`.format`/`join`/f-string resolver (`resolve_python_prompt_expr`), Google ADK `extract_adk_instruction`, CrewAI factory extractor (`extract_factory_agent_task_prompts`), and apostrophe-safe Python/TS call prompt extractors. |
| `awo/ingestion/python_parser.py` | 343L | `scan_python_file`; Python AST extractor scanning top-level functions, `ClassDef` methods, `AGENT_ID` CrewAI factories, Google ADK singular `instruction=`, const/concat expressions, `additional_calls`, tool purity, and prompt slots. |
| `awo/ingestion/ts_parser.py` | 138L | `scan_ts_file`; call-bounded apostrophe-safe extractor for TypeScript/JavaScript AI SDK (`ai`, `@ai-sdk/*`, `openai`, `anthropic`, `fetch`/`axios` stripping LLM `fetch` own POST header before mutating checks), system+user `prompt` templates, and `statement_start`/`statement_end` spans. |
| `awo/ingestion/prompt_scanner.py` | 241L | `scan_prompt_file`, `_scan_generic_code_file`; parses `.yaml/.yml`, `.json`, `.toml`, `.md/.txt/.prompt/.jinja/.j2` up to `24,000`/`32,000` chars preserving `prompt_key_path` & `format` metadata, plus polyglot calls in `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`. |
| `awo/ingestion/shared.py` | 326L | `SKIP_DIRS`, `is_validation_name`, `build_prompt_template` (7-dialect `extract_polyglot_slot_names` & `first_dynamic_slot_offset`), `ALL_IMPURE_HINTS`, `classify_purity_tri_state`, AST/tool purity helpers shared across parsers. |
| `awo/ingestion/runtime_collector.py` | 332L | `ingest_traces`; normalizes OTel `resourceSpans`, AWO Proxy spans, single/multi Target-MAS legacy JSON traces, nanosecond intervals, and Engine 7 message/session/turn/branch fields into `ExecutionTrace`. |
| `awo/ingestion/generic_traces.py` | 287L | `import_generic_traces`, `synthesize_graph_from_traces`; flexible alias mapping for arbitrary CSV/JSONL/NDJSON trace files preserving intervals, structured messages (up to `16,000` chars), and `observed_execution_order` fallback edges. |
| `awo/ingestion/correlator.py` | 267L | `correlate_static_and_runtime`; joins `WorkflowGraph` nodes with `ExecutionTrace` spans, calculates cost shares, prefix cacheability, determinism scores, and cycle-safe CPM critical path. |
| `awo/indexing/__init__.py` | 27L | Exports `TraceIndex`, `HybridSearchIndex`, and all budget packers. |
| `awo/indexing/trace_index.py` | 345L | `TraceIndex`; SQLite WAL 6-table relational index (`traces`, `spans`, `nodes`, `edges`, `field_stats`, `span_context_stats`), DataFrame extraction, schema profiling, stratified trace sampling. |
| `awo/indexing/context_index.py` | 282L | `extract_span_context_fields`, `segment_span_into_buckets`, `render_span_wire_prompt`, `compute_structural_noise_ratio`, `index_span_context_stats`; 6-bucket attribution and additive `span_context_stats` SQLite indexer. |
| `awo/indexing/search_index.py` | 121L | `HybridSearchIndex`; 70% TF-IDF cosine + 30% symbol overlap index returning strict Top-K relevant workflow nodes/files/spans. |
| `awo/indexing/budget_packer.py` | 343L | `minified_json`, `clip_on_line_boundary`, `summarize_value`, `pack_field_profiles`, `pack_json_diff`, `pack_agent_evidence_card`, `dedupe_prompt_group`, `pack_trace_summary`. |
| `awo/analyst/__init__.py` | 5L | Exports `TraceAnalyst`, `validate_ast_safety`. |
| `awo/analyst/context_recipes.py` | 142L | Zero-token SQL/Pandas Engine 7 recipes: `context_bucket_attribution`, `prefix_cache_audit`, `turn_decay_audit`, `retry_blast_radius`, `branch_context_entropy`. |
| `awo/analyst/trace_analyst.py` | 346L | `TraceAnalyst`, `validate_ast_safety`; runs 11 zero-token SQL/Pandas telemetry recipes (6 core + 5 context recipes) and AST-whitelisted LLM Pandas Q&A. |

#### Optimization Engines, Codemods, Evaluation, Sandbox & Enterprise Surfaces
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/optimizers/__init__.py` | 59L | Exports all 7 optimization analyzers (`analyze_agent_consolidation`, `materialize_consolidated_graph`, `verify_consolidation_counterfactually`, `calibrate_vcache_threshold`, `run_gepa_evolution`, `analyze_agent_prune`, `project_payload_by_jsonpaths`, `compute_optimal_history_window`, Engine 2/3 helpers, `apply_prompt_file_patch`) + orchestrator helpers. |
| `awo/optimizers/caching.py` | 294L | `calibrate_vcache_threshold`, `analyze_caching_opportunities`; volatile prefix rearrangement (`{today}`/`{timestamp}` decoupling) + entity-locked causal **vCache** threshold sweep with Clopper-Pearson certification & `exact_only` fallback. |
| `awo/optimizers/routing_models.py` | 211L | Pydantic Arch-5 routing IR: `CatalogModelSpec`, `CatalogSnapshot`, `RoutingPolicyConfig`, `NodeRoutingProfile`, `ShortlistEntry`, `TournamentTrialResult`, `CascadePolicySpec`, `RoutingPinRecord`, `NodeRoutingDecision`, `RoutingAuditReport`. |
| `awo/optimizers/routing_shortlist.py` | 275L | `build_node_routing_profile`, `filter_eligible_models`, `curate_pareto_shortlist`; DAG-aware profiling, JEV classification (`node_fingerprint_hash` cached), hard capability/expiration (`14d`)/ZDR/uptime filtering, and Top-`K=5` 2D Pareto shortlist curation. |
| `awo/optimizers/routing_tournament.py` | 337L | `select_stratified_samples`, `run_shadow_tournament`; fixed-seed 4-strata sampler (`N=15`, budget cap `\$0.15/node`), `VerificationGate` (`max_decision_flips=0`, `p90 <= 1.15x`), closed-form 1-hop cascade to cheapest 0-flip verified model, and latency/cost tie-breaking. |
| `awo/optimizers/routing_ledger.py` | 310L | `ModelRoutingLedger`, `compute_workflow_hash`, `compute_policy_hash`; WAL SQLite `awo_routing_pins` + `awo_routing_events` enforcing `15%` hysteresis + `CI95_low > 0` anti-churn and immediate deprecation/constraint/flip eviction. |
| `awo/optimizers/model_routing.py` | 338L | `score_task_complexity`, `analyze_model_routing`; Arch-5 Engine 2 facade uniting live OpenRouter catalog sync, Pareto shortlist, shadow tournament, 1-hop cascade, `:nitro`/`:floor`/ZDR codemod metadata, and WAL hysteresis pinning. |
| `awo/optimizers/parallel_graph.py` | 292L | `compute_tarjan_sccs`, `build_relaxed_dependency_dag`, `check_bernstein_pair`, `resolve_node_purity_status`; Tarjan SCC loop peeling, unconditional `control_flow` relaxation, and unordered Bernstein RAW/WAR/WAW + reducer checks. |
| `awo/optimizers/parallel_cpm.py` | 211L | `measure_wave_timestamp_overlap`, `compute_wave_cpm_delta`, `evaluate_rate_limit_and_kv_guard`; wall-clock concurrency suppression (`>= 0.50` across per-pair `pair_overlaps`), exact baseline-vs-projected `dag_cpm_ms`, and KV cold-start risk escalation. |
| `awo/optimizers/parallel_intra.py` | 101L | `build_intra_node_candidates`; translates single-agent loop/adjacent-IO/background-offload/nested-pool findings into bounded-concurrency (`max_concurrency=5`) candidates and populates `diagnostics.intra_node_findings`. |
| `awo/optimizers/parallel_speculative.py` | 286L | `analyze_speculative_branches`, `disambiguate_ambiguities_bounded`, `disambiguate_ambiguities_bounded_async`; lossless speculative read-only overlap (`_VERDICT_FIELDS` dep guard, exact `dag_cpm_ms` delta, live catalog discard pricing) + bounded Layer 3 JEV/LLM disambiguator. |
| `awo/optimizers/parallelization.py` | 254L | `analyze_parallelization`, `analyze_parallelization_async`; Arch 6 universal parallelization coordinator (suppresses ADK `parallel_branch` already-parallel groups) with `run_coro_safely` ASGI event-loop safety. |
| `awo/optimizers/prompt_invariants.py` | 343L | `PromptSection`, `tokenize_prompt_structure`, `extract_semantic_polarities` (`PROHIBIT`/`REQUIRE`/`FORMAT_JSON`), numeric/enum/forbidden-capability guards, `check_anti_overfit_entities`, `preserves_semantic_invariants`, `dedupe_ngrams_and_demos`, indented/prose `compress_prompt_lines`. |
| `awo/optimizers/prompt_signals.py` | 312L | `detect_redundancy_metrics`, `extract_trace_reflection_signals` (multi-task JSON/tool/code-SQL/policy/decode verbosity mining), TextGrad `propagate_upstream_credit` (`MAX_CREDIT_HOPS_BOUND = 2`), GEPA anti-overfit `sample_entities`. |
| `awo/optimizers/prompt_economics.py` | 223L | `resolve_model_rates`, `compute_kv_and_decode_cost_delta_1k`, `compute_ttft_tpot_latency_delta_pct` (`PREFILL_TO_DECODE_SPEEDUP = 8.0`), CCoT/TALE `is_decode_verbosity_eligible` safety guardrails. |
| `awo/optimizers/prompt_eval.py` | 266L | `PromptVariant`, decoupled `evaluate_variant_metrics`, ordinal offline dominance (`MIN_SAVED_TOKENS_BOUND = 4`), `pareto_frontier`, WAL SQLite `PromptReflectionLedger` (`awo_prompt_reflection_cache`). |
| `awo/optimizers/prompt_mutations.py` | 200L | Non-destructive `mutate_schema_compact`, task-aware `mutate_failure_guard`, `crossover_pareto_variants`, section-chunked `reflect_chunked_sync`/`reflect_chunked_async` (`SECTION_CHUNK_THRESHOLD_TOKENS = 1800`). |
| `awo/optimizers/prompt_gepa.py` | 291L | `run_gepa_evolution`, `run_gepa_evolution_async`; decoupled 3-objective Arch-5 GEPA coordinator across sync/async loops with anti-overfit entity checks & seed deduplication. |
| `awo/optimizers/prompt_opt.py` | 286L | `count_tokens`, `compress_prompt_preserving_invariants`, `analyze_prompt_optimization`, `analyze_prompt_optimization_async`, `build_openrouter_reflect_fn`, `build_async_openrouter_reflect_fn` (dynamic `max_tokens` up to `8192`). |
| `awo/optimizers/agent_prune.py` | 235L | `analyze_agent_prune`; AgentPrune one-shot spatial redundant edge pruning (`topo_edge_prune_*`, transitive shortcuts & `<3%` zero-info broadcasts) and converged temporal round capping (`topo_round_cap_*`, cosine `>=0.96`, `0` flips). |
| `awo/optimizers/consolidation_models.py` | 110L | Pydantic v2 IR contracts for Engine 5 Arch 5: `ConsolidationConfig` (`1A/2A/3A`), `FusionBarrier`, `IntrinsicNodeLoad`, `CompositePromptSpec`, `ChainSegmentSolution`, `ConsolidationPlan`. |
| `awo/optimizers/consolidation_barriers.py` | 230L | `detect_fusion_barriers`; Tarjan-SCC cycle peeling, HITL/validation-gate (plus optional JEV), pure-vs-impure/opaque tool barriers, role interference separation, and SESE maximal linear chain decomposition. |
| `awo/optimizers/consolidation_combiner.py` | 347L | `extract_canonical_clauses`, `compose_canonical_clauses`, `extract_cognitive_objectives`, `select_dominant_model`, `compute_segment_external_outputs`, `synthesize_composite_prompt`, `materialize_consolidated_graph`; associative clause-union & flag-free graph rewriter. |
| `awo/optimizers/consolidation_dp.py` | 324L | `evaluate_segment`, `solve_chain_exact_dp`, `analyze_agent_consolidation`, `verify_consolidation_counterfactually`; exact global Bellman DP (`0 <= i < j <= n`) with intrinsic `Phi(S)` bounds, bounded closure, and 4-Tier Gate verification. |
| `awo/optimizers/topology.py` | 131L | `analyze_topology`; safer rule-to-code compilation (`not is_validation_gate`, `len(tools)==0`, `call_count>=15`), pass-through pruning, delegates chain consolidation to `analyze_agent_consolidation`, and `analyze_agent_prune`. |
| `awo/optimizers/handoff_jsonpath.py` | 179L | `extract_jsonpath_weights`, `infer_consumed_jsonpaths`, `project_payload_by_jsonpaths`, `find_nested_prunable_paths`; recursive nested dict/`[*]` JSONPath def-use extraction & runtime projector. |
| `awo/optimizers/handoff.py` | 266L | `ArtifactStore`, `analyze_data_handoffs`; top-level & recursive nested JSONPath def-use projection (`handoff_nested_*`, protecting `final_output`) + active-consumer-validated artifact offload (`requires_shadow_validation=True`). |
| `awo/optimizers/context_lenses_a.py` | 304L | `infer_topology_fingerprint`, `evaluate_cache_vs_prune`, `lcp_prefix_audit`, `dead_context_audit`; Layer A Lens 1 (byte-0 LCP & canonical JSON serialization check) + Lens 2 (`<2%` utilization) + KV break-even guard. |
| `awo/optimizers/context_window.py` | 110L | `compute_optimal_history_window`; empirical lookback lag recall curve calibrating smallest window `W*` achieving `>=95%` lookback recall (`default=2`, tight `W=1` on independent >=3-turn histories). |
| `awo/optimizers/context_lenses_b.py` | 334L | `turn_decay_audit`, `retry_blast_radius`, `branch_variance_audit`, `extract_guard_and_rule_pairs`; Layer A Lenses 3–6 (data-driven `W*` lookback window, growth slope, noise ratio, dead compactor, cross-turn leakage, cycle blast radius, idempotent retries, blind validator, branch matrix, code-vs-prompt rules). |
| `awo/optimizers/context_reasoner.py` | 278L | `deduplicate_code_vs_prompt_rules`, `verify_dead_context_blocks`, `synthesize_architectural_remediations`; Layer B selective hybrid (`GeminiProvider`/OpenRouter + `typesafe/jev-1.14`) over `<= 2,400`-char compressed cards with offline safety policy protection. |
| `awo/optimizers/context_candidates.py` | 300L | `project_virtual_fixes`, `build_candidates_and_roadmap`, `verify_context_candidates_counterfactually`; virtual fixed-point IR projection & Layer C counterfactual 4-Tier auto-revert + Causal Pin Ledger. |
| `awo/optimizers/context_bloat.py` | 212L | `DeepContextBloatEngine`, `analyze_context_bloat`; bounded 3-pass fixed-point Engine 7 coordinator + mathematical idempotence check (`remaining_findings == 0`). |
| `awo/optimizers/orchestrator.py` | 339L | `detect_plan_conflicts`, `select_pareto_candidates`, `OptimizationOrchestrator` (`build_plan`, `build_plan_async`); auto-wires reflection cleanly in sync & ASGI async loops, links `prompt_prefix_overlap` & Engine 7/2/3/5/6 conflicts, passes `effective_prompt_tokens` & `CausalPinLedger`, and computes Non-Dominated Pareto Frontier. |
| `awo/codemods/__init__.py` | 17L | Exports Python, TS, and external YAML/JSON/TOML/MD/Jinja prompt patchers. |
| `awo/codemods/prompt_file_patcher.py` | 199L | `apply_prompt_file_patch`, `apply_external_prompt_patches`; section/YAML/JSON/TOML/MD/Jinja lossless prompt patching & unified diffs. |
| `awo/codemods/python_codemod.py` | 337L | `CodemodResult`, `build_unified_diff`, `apply_python_codemods`, `apply_codemods_to_repo`; LibCST transformer (`leave_Call`, `leave_DictElement`, `leave_SimpleString`, `leave_ConcatenatedString`, `leave_FormattedString`), `ClassName.method` scoping, external file dispatch, and safe advisory skips. |
| `awo/codemods/ts_codemod.py` | 140L | `apply_ts_codemods`; comment-preserving JS/TS model swap, SDK `baseURL` injection, and scoped prompt/template diff emission. |
| `awo/evaluation/__init__.py` | 23L | Exports equivalence metrics, `VerificationGate`, `GateThresholds`, OpenRouter judge builder. |
| `awo/evaluation/equivalence.py` | 345L | `clopper_pearson_ci`, `clopper_pearson_upper_error`, `compute_tier1_equivalence`, `compute_tier2_cosine`, `evaluate_swap_consistent_pair`, `paired_bootstrap_ci` (`cluster_ids` session-clustered bootstrap); pure-stdlib binomial bounds & ID-safe decision parity. |
| `awo/evaluation/gate.py` | 276L | `GateThresholds` (optional `min_tier0_ci95_low` / `max_flip_rate_ci95_high`), `VerificationGate`, `select_pareto_verified_configs`, `build_openrouter_judge_callable`; 4-tier acceptance gate emitting Clopper-Pearson bounds & clustered bootstrap flags. |
| `awo/sandbox/__init__.py` | 12L | Exports sandbox & shadow runner classes. |
| `awo/sandbox/code_sandbox.py` | 124L | `compute_tree_hashes`, `SandboxTestResult`, `IsolatedCodeSandbox`; temp workspace copy, codemod patching, pytest/tsc verification, source-hash invariance proof. |
| `awo/sandbox/shadow_runner.py` | 149L | `ShadowSamplePair` (`cluster_id`), `ShadowReplayResult`, `ShadowReplayRunner`; async concurrent replay preserving session cluster keys for downstream gate bootstrap. |
| `awo/providers/__init__.py` | 43L | Exports `BaseLLMProvider`, `create_provider`, `create_target_agent_provider`, `GeminiConfigError`, `GeminiProvider`, `GroqPoolProvider`, `OpenRouterProvider`, `TwoTierSemanticCache`. |
| `awo/providers/base.py` | 336L | `MODEL_PRICING_CATALOG`, `ModelPricing`, `LLMRequest`, `LLMResponse`, `UsageMetrics`, `ProviderError`, `OpenRouterConfigError`, `GeminiConfigError`, `ProviderExhaustedError`, `create_provider`, `create_target_agent_provider`, `estimate_cost_usd`. |
| `awo/providers/gemini.py` | 186L | `GeminiProvider`; Google Gemini OpenAI-compatible completions (billed to GCP credits) with loop-safe `httpx.AsyncClient` + optional OpenRouter TypeSafe JEV fast-pass (`typesafe/jev-1.14`). |
| `awo/providers/openrouter.py` | 247L | `OpenRouterProvider`, `apply_openrouter_routing_suffix`; OpenRouter completions supporting `:nitro`/`:floor`, `provider` + `zdr`, native `models: [...]` fallback arrays, `cache_control`, `reasoning_tokens` capture, HTTP `402` fast-fail, and `call_jev`. |
| `awo/providers/openrouter_catalog.py` | 275L | `OpenRouterCatalogClient`, `parse_openrouter_models_payload`, `merge_endpoints_telemetry`, `compute_catalog_hash`, `estimate_catalog_cost_per_1k`; live `/models` + null-safe `/endpoints` sync quantized into WAL SQLite (`24h` TTL) with legacy/offline adapters. |
| `awo/providers/groq_pool.py` | 308L | `GroqPoolProvider`; header-aware token bucket + least-loaded slot scheduler across up to 20 keys with HTTP 429/TPD cooldown & failover. |
| `awo/providers/groq_slots.py` | 134L | `parse_duration_seconds`, `GroqKeySlot`; parses Go-style Groq retry/reset headers (`2m3s`, `500ms`) & computes effective slot headroom score. |
| `awo/providers/cache.py` | 304L | `canonical_prompt_text`, `compute_exact_key`, `compute_prefix_hash`, `TwoTierSemanticCache`; tenant/prefix/`response_format`/dynamic-user-only SQLite WAL cache with numeric/ID/date/negation `_entity_signature` safety guard & schema migration. |
| `awo/billing/__init__.py` | 5L | Exports `SavingsLedger`, `SavingsEntry`. |
| `awo/billing/savings_ledger.py` | 327L | `SavingsLedger`, `SavingsEntry`, `_compute_entry_hash`; immutable SHA-256 hash-chained SQLite savings ledger, chain integrity audit & 20% gain-share invoicing. |
| `awo/gateway/__init__.py` | 5L | Exports `create_proxy_app`. |
| `awo/gateway/runtime_router.py` | 271L | `RuntimeRouter`, `RuntimeRoutePlan`; `<5ms` SQLite pin lookup (`ModelRoutingLedger`), tool-safe live-catalog routing, native `models: [...]` failover, and 1-hop JSON/tool-call/refusal cascade escalation. |
| `awo/gateway/proxy.py` | 304L | `ChatCompletionRequest`, `_choose_routed_model`, `create_proxy_app`; OpenAI-compatible `/v1/chat/completions`, live `/v1/models`, `/v1/awo/*` caching + `RuntimeRouter` cascade + `ActivityLog` + `SessionStore`. |
| `awo/mcp/__init__.py` | 40L | Exports `InstructorLoopEngine`, `create_awo_mcp_server`, `handle_mcp_jsonrpc`, `mcp_endpoint_info`, loop tools, and legacy `tool_awo_*` callables. |
| `awo/mcp/loop_models.py` | 183L | `LoopPhase`, `DirectiveEnvelope`, `DiscoverySubmission`, `TelemetrySubmission`, `TargetedDetailsSubmission`, `ExecutionVerificationSubmission`; neutral client-sandbox observability contracts + `context_forensics`. |
| `awo/mcp/loop_store.py` | 188L | `LoopStateRecord`, `LoopStore`; SQLite WAL `awo_loop_sessions` store persisting rotated single-use `step_token`s and partial IR/wave state. |
| `awo/mcp/context_probes.py` | 227L | `CONTEXT_FORENSIC_PROBE_SNIPPET`, `translate_context_candidate_to_directive`, `hydrate_context_forensics`; zero-raw-trace local probe (timestamps, `pair_overlaps`, `tool_errors`, `p50/p95_completion_tokens`, gate pass rates) & neutral MCP directive translator. |
| `awo/mcp/parallel_directives.py` | 120L | `translate_parallel_candidate_to_directive`; IP-safe opaque directive translator across wave (`pair_overlaps`), intra-node loop/IO/offload/pool, and speculative read-only subtypes. |
| `awo/mcp/routing_probes.py` | 82L | `ROUTING_SANDBOX_EVAL_SNIPPET`, `translate_routing_candidate_to_directive`, `confirm_verified_routing_pins`; IP-safe MCP sandbox challenger evaluator & verified routing pin persistence. |
| `awo/mcp/ir_assembler.py` | 314L | `assemble_workflow_graph`, `assemble_workflow_stats_and_traces`, `identify_targeted_fetch_nodes`; server-side IR construction + forensic/purity hydration. |
| `awo/mcp/directive_builder.py` | 337L | `FORBIDDEN_IP_TERMS`, `translate_candidate_to_directive`, `format_verification_rejection`, `build_*_directive`; opaque action directives with expanded Engine 2, 3, 4, 5, 7, & Sprint 2 anti-leak guard plus rich structured external-prompt, verbosity, merge, & filter actions. |
| `awo/mcp/loop_verifier.py` | 266L | `usable_api_key`, `resolve_optimizer_provider`, `create_loop_provider`, `evaluate_wave_samples`, `record_verified_wave`, `build_*_directive`; safe 4-Tier verification, routing pin confirmation, & `SavingsLedger` / `SessionStore` persistence. |
| `awo/mcp/loop_engine.py` | 330L | `InstructorLoopEngine`; stateful closed-loop coordinator handling conditional Phase 2b deep-dives, sandbox guards, Engine 7 context audit persistence, wave execution (routing challengers, Pareto-only speculative filter), remediation caps, and live UI sync. |
| `awo/mcp/loop_tools.py` | 200L | `tool_awo_begin_optimization`, `tool_awo_submit_observation`, `tool_awo_get_session_status`, `tool_awo_abort_session`, `register_instructor_loop_tools`, native MCP prompt (`awo-optimize-workflow`), and readable `CallToolResult` error surfacing. |
| `awo/mcp/http_transport.py` | 129L | `handle_mcp_jsonrpc`, `mcp_endpoint_info`; Streamable HTTP JSON-RPC 2.0 adapter supporting `tools/*`, `prompts/list`, `prompts/get`, and `structuredContent`. |
| `awo/mcp/server.py` | 347L | `create_awo_mcp_server` (`MCPServer`); mounts Instructor Loop tools + `awo_get_savings_report` by default, gating legacy uploader tools behind `AWO_ENABLE_LEGACY_MCP_TOOLS=1`. |
| `awo/integrations/__init__.py` | 1L | Integration namespace marker. |
| `awo/integrations/github_app/__init__.py` | 6L | Exports `PRLinter`, `PRLintReport`, `PRCreator`, `PRPatchBundle`. |
| `awo/integrations/github_app/pr_linter.py` | 96L | `PRLinter`, `PRLintReport`; scans repos/snippets and formats Markdown PR audit tables (rendering negative-USD speculative trade-offs cleanly) plus graph/stats capture. |
| `awo/integrations/github_app/pr_creator.py` | 102L | `PRCreator`, `PRPatchBundle`; validates patches inside `IsolatedCodeSandbox` and optionally opens GitHub PRs via REST API. |

### 3.3 `awo` Test Suite (`tests_awo/` — 16 Files, 86 Tests)

| File | Lines | Verified Test Coverage |
| :--- | ---: | :--- |
| `tests_awo/conftest.py` | 15L | Autouse fixture isolating `AWO_STORAGE_DIR` per test into `tmp_path/.awo_data`. |
| `tests_awo/test_codemods_and_gate.py` | 177L | LibCST/TS lossless codemods preserving comments, `IsolatedCodeSandbox` SHA-256 hash invariance + pytest execution, Shadow Replay + 4-Tier Gate. |
| `tests_awo/test_dynamic_office_sessions.py` | 202L | Dynamic session empty default (`[]`), Option 1 multipart upload & name inference, HITL scope approval, DELETE, Option 2 `/mcp` + `WS /ws/enterprise` live sync + 4-Tier gate attachment, Option 3 Live Proxy + PR Lint sessions, and `AWO_API_KEY` enforcement. |
| `tests_awo/test_enterprise_surfaces.py` | 295L | `SavingsLedger` SHA-256 chain & tamper detection, Proxy routing/cache/billing headers, `PRLinter`/`PRCreator`, CLI/MCP tools, FastAPI `/api/v2` health/pool/scan/optimize/savings & traversal block. |
| `tests_awo/test_enterprise_visual_platform.py` | 283L | `ActivityLog` secret scrubbing & `since_id` tailing; `.zip` (with zip-slip rejection), `.ipynb`, `.go`, `.toml`, arbitrary JSON traces; `/api/v2/drop/upload`, `/api/v2/query`, `/api/v2/skill`, `/api/v2/verify` (pass + Tier-1 flip), `/api/v2/pr-lint`, `/api/v2/proxy/v1/chat/completions` (MISS->HIT + ledger increment), `/api/v2/activity`, `WS /ws/enterprise`. |
| `tests_awo/test_indexing_and_analyst.py` | 349L | Drop-anything unstructured repo + CSV trace-only synthesis, `TraceIndex` + `HybridSearchIndex` + sandboxed `TraceAnalyst` AST safety, `budget_packer` token reduction verification, OpenRouter provider isolation & HTTP 402 fast-fail. |
| `tests_awo/test_ingestion.py` | 220L | Polyglot Python/CrewAI/PydanticAI/TS parsing, tool purity classification, OTel/Proxy/legacy trace normalization, CPM correlation. |
| `tests_awo/test_optimizers.py` | 272L | Individual guardrails & outputs across all 6 engines + `OptimizationOrchestrator` Pareto selection & conflict resolution. |
| `tests_awo/test_providers_and_engine.py` | 468L | `AWOSettings` secret masking & test isolation, Go duration parsing, 50-concurrent `GroqPoolProvider` calls + 429 failover, mocked `OpenRouterProvider`, mocked `GeminiProvider` + OpenRouter JEV fast-pass & single-container SPA routing, `TwoTierSemanticCache`, `AsyncDAGEngine` HITL waves, zero legacy imports assertion. |
| `tests_awo/test_mcp_instructor_loop.py` | 534L | Instructor-Executor loop tests: default opaque tool/prompt surface (HTTP + stdio), `FORBIDDEN_IP_TERMS` non-disclosure checks, conditional Phase 2b deep-dive, `main_repo_untouched` & `wave_index` sandbox enforcement, remediation cap/abort, `SessionStore` sync, provider/event-loop regression checks, and `<= 350`-line AST module cap audit. |
| `tests_awo/test_context_bloat_engine.py` | 370L | Engine 7 multi-archetype verification (LangGraph multi-turn/retry/dead-compactor, CrewAI branch kitchen-sink & KV break-even guard, ReAct raw JSON/HTML noise & cross-turn leak, TS Vercel AI SDK + Zod + Layer C counterfactual auto-revert pinning), Orchestrator zero double-counting, MCP `FORBIDDEN_IP_TERMS` + probe test, and `BRAIN.md` invariant audit (`<= 350L`, 0 unused imports, 0 legacy imports, 0 Target-MAS leakage). |
| `tests_awo/test_model_routing_engine.py` | 437L | Engine 2 Arch 5 verification: catalog quantization & 5-run idempotence, jitter immunity, null `/endpoints` handling, 0-flip Gate + closed-form 1-hop cascade + `\$0.15/node` budget cap, hysteresis 5% hold vs >=25% switch vs 14d deprecation eviction, zero double-counting with Engine 7, `RuntimeRouter` live `/v1/models` + cascade escalation, TS codemod & MCP sandbox pin confirmation. |
| `tests_awo/test_parallelization_engine.py` | 566L | Engine 3 Arch 6 verification across all 10 archetypes + Track A & P0 safety regressions: CrewAI DAG fan-out, Tarjan SCC cyclic LangGraph, ADK `ParallelAgent`/`SequentialAgent`/`LoopAgent` + class method AST scan, HTTP-only `.get`/`.post` & loop-carried RAW/WAR, word-boundary purity, unordered Bernstein RAW, per-pair `pair_overlaps`, Gate dropped-decision flips, tenant/entity/prefix semantic cache isolation, indented/fenced prompt preservation, validator/DP topology guards, and offline static policy protection. |
| `tests_awo/test_sprint2_research_upgrades.py` | 268L | Sprint 2 verification across all 6 research pillars: vCache false-hit `exact_only` fallback vs. `<= 5%` certified sweep, trace-guided GEPA Pareto evolution & invariant checks, AgentPrune spatial shortcut/broadcast edges & temporal round capping, nested JSONPath dict/`[*]` projection & runtime projector, empirical `W*` lookback window & audit Markdown rendering, and Clopper-Pearson + session-clustered bootstrap gate + MCP IP compliance. |
| `tests_awo/test_prompt_optimization_engine.py` | 369L | Engine 4 Arch 5 verification across 11 universal archetypes (indented Python f-strings, YAML/Jinja/ADK/CrewAI factories, TypeScript `${}`, code/SQL tracebacks, tool-calling errors, decode verbosity & CCoT quantitative safety exclusion, upstream TextGrad blame attribution, KV+TTFT/TPOT ROI, WAL SQLite ledger reproducibility & anti-overfit, ASGI event-loop safety, external YAML/Python `FormattedString` patching & `<= 350L`/isolation audits) plus real `invoice_processing` benchmark validation. |
| `tests_awo/test_agent_consolidation_engine.py` | 379L | Engine 5 Arch-5 verification: blind flag-free anonymized Pass-2 fixed-point idempotency across chain lengths `2,3,4,5,6,8,10`, incremental addition Pass-3 -> Pass-4 convergence, SESE barriers (diamond DAGs, validation/JEV gates, impure/opaque tools, Tarjan cycles, HITL, intrinsic `1A` ceilings), heterogeneous `2A` cost gating, `3A` opt-in LLM polish + invariant fallback, 4-Tier Gate flip rejection, Orchestrator overlap links, `4A` advisory codemods, MCP IP compliance, and real `procurement_supplier_selection` & `customer_support` benchmark convergence. |

### 3.4 FastAPI Control Plane (`Target-MAS-Dataset-main/api/` — 19 Python Files)

| File | Lines | Key Symbols & Role |
| :--- | ---: | :--- |
| `Target-MAS-Dataset-main/api/__init__.py` | 1L | Package marker. |
| `Target-MAS-Dataset-main/api/main.py` | 200L | `create_app`; FastAPI factory, Render/Cloud Run/localhost CORS (`expose_headers` for `X-AWO-*`), unauthenticated `/health`, `AWO_API_KEY`-protected `/mcp` (Streamable HTTP JSON-RPC aligned to `project_root` DB) + `/ws/enterprise`, mounts 5 routers + optional React SPA `dist/`. |
| `Target-MAS-Dataset-main/api/routes/__init__.py` | 15L | Exports `agents_router`, `enterprise_router`, `experiments_router`, `reports_router`, `workflows_router`. |
| `Target-MAS-Dataset-main/api/routes/enterprise.py` | 652L | All `/api/v2/*` routes: `health`, `pool`, `activity`, `skill`, `sessions`, `sessions/latest`, `sessions/{id}`, `sessions/{id}/approve`, `scan`, `optimize`, `drop`, `drop/upload`, `query`, `verify`, `pr-lint`, `proxy/v1/*`, `savings`. |
| `Target-MAS-Dataset-main/api/routes/workflows.py` | 81L | `/api/workflows`: inventory, overview, fixed historical baseline traces, candidate review, HITL scope approval. |
| `Target-MAS-Dataset-main/api/routes/agents.py` | 22L | `/api/agents/{workflow_id}` agent metadata & telemetry. |
| `Target-MAS-Dataset-main/api/routes/experiments.py` | 73L | `/api/experiments`: list, start sandbox experiment, status, results, event replay. |
| `Target-MAS-Dataset-main/api/routes/reports.py` | 21L | `/api/reports/{experiment_id}` downloadable JSON + Markdown bundle. |
| `Target-MAS-Dataset-main/api/schemas/__init__.py` | 23L | Schema re-exports. |
| `Target-MAS-Dataset-main/api/schemas/agent.py` | 66L | `AgentProfile`, `WorkflowSummary`, `WorkflowOverviewResponse`, `WorkflowReviewResponse`, `ApproveScopeRequest`. |
| `Target-MAS-Dataset-main/api/schemas/events.py` | 16L | `OfficeEvent`. |
| `Target-MAS-Dataset-main/api/schemas/experiment.py` | 148L | `BaselineResponse`, `QualityCriteriaInput`, `EquivalenceCriteriaInput`, `ExperimentStartRequest`, `ExperimentStatusResponse`, `ExperimentResultsResponse`. |
| `Target-MAS-Dataset-main/api/services/__init__.py` | 7L | Exports `ArtifactService`, `EventService`, `ExperimentService`. |
| `Target-MAS-Dataset-main/api/services/dynamic_workplace_service.py` | 496L | `build_session_summary`, `build_dynamic_workplace_bundle`; projects any dynamic `SessionStore` record into Workplace `overview`, `baseline`, `review`, `results`, `report_bundle` (incl. `context_audit` & `context_audit_markdown`), `diffs`, positive primary `red_pct`, clean `+$X.XXXX *(latency trade-off)*` formatting (excluding opt-in speculative IDs from auto-approval), and 7th `context_bloat` lens. |
| `Target-MAS-Dataset-main/api/services/enterprise_service.py` | 449L | `infer_workflow_id_from_files`, `extract_uploaded_files`, `require_enterprise_api_key`, `is_authorized_awo_key`, `build_skill_and_mcp_bundle`, `handle_embedded_proxy_completion`. |
| `Target-MAS-Dataset-main/api/services/artifact_service.py` | 510L | `validate_safe_id`, `ArtifactService`; read-only loader for baselines, approved scopes, saved studies; path-traversal protection. |
| `Target-MAS-Dataset-main/api/services/ast_metadata.py` | 193L | `ast_expr_to_text`, `normalize_responsibilities`, `extract_workflow_agent_metadata`. |
| `Target-MAS-Dataset-main/api/services/event_service.py` | 114L | `EventService`; thread-safe WebSocket broadcaster + JSONL tailer scrubbing API secrets. |
| `Target-MAS-Dataset-main/api/services/experiment_service.py` | 406L | `DuplicateExperimentError`, `ExperimentService`; runs optimization experiments cleanly in background threads. |

### 3.5 Target-MAS Optimization Agent (`Target-MAS-Dataset-main/optimization_agent/` — 68 Python Files)

| File | Lines | Key Symbols & Responsibilities |
| :--- | ---: | :--- |
| `optimization_agent/__init__.py` | 48L | Top-level exports for discovery agent, review, sandbox, and reporting. |
| `optimization_agent/state.py` | 97L | `OptimizationCandidate`, `OptimizationAgentState`; TypedDict state for LangGraph pipeline. |
| `optimization_agent/agent.py` | 333L | `build_optimization_graph`, `OptimizationDiscoveryAgent`; 10-stage MCP retrieval + discovery + tradeoff + tiering + reporting LangGraph. |
| `optimization_agent/pipeline.py` | 362L | `stage_1_discovery`..`stage_6_latency` and evidence-retrieval LangGraph nodes. |
| `optimization_agent/discovery.py` | 540L | `OptimizationDiscoveryEngine`, `verify_dependency_independence`, `discovery_analysis`; orchestrates 5 dimensions (`consolidation`, normalized DAG + runtime-ordered `parallelization`, high-stakes-filtered `model_selection`, `prompt_optimization`, `data_handoff`). |
| `optimization_agent/key_manager.py` | 247L | `mask_key`, `GroqKeyManager`, `get_default_key_manager`; dedicated key-per-dimension allocation + sanitization. |
| `optimization_agent/llm_client.py` | 282L | `OptimizerLLMClient`, `get_optimizer_llm_client`; OpenRouter client with SQLite SHA-256 response cache, throughput routing, HTTP 402 fast-fail, and lazy `GroqConsolidationClient` fallback. |
| `optimization_agent/tradeoff.py` | 169L | `TradeoffEvaluator`, `tradeoff_assessment`; scores risk/benefit feasibility and assigns Tiers 1–4. |
| `optimization_agent/report.py` | 710L | `generate_json_report`, `generate_markdown_report`, `generate_report`. |
| **Consolidation (`consolidation/`)** | | |
| `consolidation/__init__.py` | 63L | Exports `AgentConsolidationEngine` & helpers. |
| `consolidation/engine.py` | 589L | `AgentConsolidationEngine`; orchestrates Stages 1–4 + candidate emission (defaults to OpenRouter via `get_optimizer_llm_client`). |
| `consolidation/token_budget.py` | 290L | `resolve_model_context_window`, `count_tokens`, `extract_agent_static_prompt`, `evaluate_context_budget`; 70% context budget check. |
| `consolidation/segmentation.py` | 436L | `extract_sequential_chains`, `segment_sequential_chain`; 50% cumulative token segmentation & recursive splitting. |
| `consolidation/validator_classifier.py` | 336L | `build_agent_classification_payload` (uses `pack_agent_evidence_card`), `validate_classification_output`, `classify_agents_with_groq`; excludes independent validators. |
| `consolidation/prompt_combiner.py` | 396L | `check_group_io_compatibility`, `compute_required_group_schemas`, `validate_combined_prompt_output`, `generate_and_validate_unified_prompt` (uses `dedupe_prompt_group`). |
| `consolidation/groq_client.py` | 169L | `GroqConsolidationClient`, `_parse_json_response`; kept for explicit `groq_client` unit tests and Groq fallback. |
| **Data Handoff (`data_handoff/`)** | | |
| `data_handoff/__init__.py` | 41L | Exports `DataHandoffOptimizationEngine`. |
| `data_handoff/engine.py` | 192L | `DataHandoffOptimizationEngine`. |
| `data_handoff/handoff_extractor.py` | 192L | `extract_verified_handoffs`; Stage 1 inter-agent handoff detection. |
| `data_handoff/payload_analyzer.py` | 182L | `analyze_payloads`; Stage 2 per-field bytes/tokens/redundancy metrics. |
| `data_handoff/consumer_mapper.py` | 249L | `map_consumer_requirements`; Stage 3 deterministic required/used/conditional/uncertain classification. |
| `data_handoff/groq_semantic_analyzer.py` | 231L | `validate_groq_semantic_output`, `analyze_handoff_semantically_with_groq`; Stage 4 statistical `pack_field_profiles` + compact classification (zero raw nested dumps). |
| `data_handoff/recommendation_engine.py` | 245L | `build_handoff_recommendation`; Stage 5 compact schema & token savings calculation. |
| **Model Selection (`model_selection/`)** | | |
| `model_selection/__init__.py` | 64L | Exports 2-Agent JEV workflow & catalog helpers. |
| `model_selection/groq_catalog.py` | 214L | `MODEL_CATALOG`, `GENERAL_PURPOSE_GROQ_MODELS`, `get_live_groq_models`, `resolve_available_llms`. |
| `model_selection/eligibility_filter.py` | 115L | `agent_requires_tools`, `estimate_context_requirement`, `filter_eligible_models`; rejects deprecated/unhosted Llama models & enforces context/tool checks. |
| `model_selection/mcp_context_builder.py` | 270L | `compact_text`, `calculate_workflow_token_reference`, `build_agent_context_from_mcp`. |
| `model_selection/jev_client.py` | 123L | `get_jev_api_key`, `call_jev`; OpenRouter-first `typesafe/jev-1.14` with direct TypeSafe fallback. |
| `model_selection/agent1_requirement_analyzer.py` | 171L | `build_agent1_questions`, `extract_score_answer`, `run_agent1_requirement_analyzer`. |
| `model_selection/agent2_model_selector.py` | 195L | `build_agent2_state`, `validate_model_selection`, `run_agent2_model_selector`. |
| `model_selection/orchestrator.py` | 276L | `build_model_selection_graph`, `run_model_selection`, `load_cached_jev_recommendation`, `resolve_jev_agent2_recommendation`. |
| **Prompt Optimization (`prompt_optimization/`)** | | |
| `prompt_optimization/__init__.py` | 33L | Exports `PromptOptimizationEngine`. |
| `prompt_optimization/engine.py` | 426L | `PromptOptimizationEngine`. |
| `prompt_optimization/inspector.py` | 178L | `inspect_prompt_redundancy`. |
| `prompt_optimization/optimizer.py` | 329L | `build_optimization_request_payload`, `validate_optimized_prompt_output`, `optimize_prompt_with_groq`. |
| `prompt_optimization/token_savings.py` | 84L | `calculate_token_savings`. |
| **Review & HITL (`review/`)** | | |
| `review/__init__.py` | 47L | Exports `CandidateReviewSession`, LangGraph HITL helpers. |
| `review/models.py` | 449L | Candidate card view models, dimension/tier normalization. |
| `review/session.py` | 514L | `CandidateReviewSession`; filtering, selection, risk acknowledgement, persistence. |
| `review/langgraph_handoff.py` | 298L | `build_optimization_graph_with_approval`, `resume_graph_with_approval`. |
| `review/ui.py` | 362L | Legacy Streamlit candidate review component. |
| **Sandbox, Evaluators & Runtime (`sandbox/`)** | | |
| `sandbox/__init__.py` | 117L | Sandbox exports. |
| `sandbox/candidate_router.py` | 281L | `detect_conflicts`, `CandidateExecutionRouter`. |
| `sandbox/manager.py` | 337L | `SandboxEnvironment`, `compute_directory_hashes`; isolated copy + original hash lock. |
| `sandbox/experiment.py` | 1156L | `SandboxExperimentRunner`; end-to-end baseline matching, sandbox execution, quality/equivalence eval, reports. |
| `sandbox/langgraph_nodes.py` | 486L | End-to-end LangGraph sandbox pipeline nodes. |
| `sandbox/validation/__init__.py` / `validator.py` | 5L / 218L | `validate_sandbox`; syntax, schema, import, original-hash verification. |
| `sandbox/executors/__init__.py` / `base.py` | 19L / 188L | `BaseOptimizationExecutor`. |
| `sandbox/executors/consolidation.py` | 201L | `AgentConsolidationExecutor`. |
| `sandbox/executors/parallelization.py` | 142L | `ParallelizationExecutor`. |
| `sandbox/executors/model_selection.py` | 223L | `ModelSelectionExecutor`. |
| `sandbox/executors/prompt_optimization.py` | 106L | `PromptOptimizationExecutor`. |
| `sandbox/executors/data_handoff.py` | 139L | `DataHandoffExecutor`. |
| `sandbox/evaluation/__init__.py` | 59L | Evaluator exports. |
| `sandbox/evaluation/baseline_loader.py` | 660L | `load_historical_baseline_evidence`, deterministic SHA-256 input matching. |
| `sandbox/evaluation/equivalence_evaluator.py` | 867L | 3-Layer behavioral equivalence evaluator (Layer 1 decision match, Layer 2 TF-IDF cosine, Layer 3 OpenRouter diff-only LLM judge). |
| `sandbox/evaluation/evaluator.py` | 801L | `evaluate_experiment`, `classify_final_experiment_assessment`. |
| `sandbox/evaluation/quality_evaluator.py` | 581L | `evaluate_agent_output_quality`, `evaluate_workflow_quality` (OpenRouter LLM judge). |
| `sandbox/evaluation/ragas_evaluator.py` | 861L | `evaluate_with_ragas`, `evaluate_quality_acceptance` (configured on OpenRouter judge model). |
| `sandbox/evaluation/workflow_selector.py` | 362L | `select_best_workflows_pareto`. |
| `sandbox/reports/__init__.py` / `generator.py` | 13L / 696L | Generates `execution_report.json` & `execution_report.md`. |
| `sandbox/runtime/__init__.py` | 13L | Runtime exports. |
| `sandbox/runtime/process_manager.py` | 497L | `LocalSubprocessExecutionManager`; runs sandboxed MAS workflows in isolated subprocesses. |
| `sandbox/runtime/runner.py` | 1319L | `SandboxWorkflowRunner`; executes MAS DAG waves strictly on Groq (`GROQ_API_KEY_*`) or trace replay fallback. |
| `sandbox/runtime/worker.py` | 308L | Subprocess worker entrypoint (`execute_worker_request`). |

### 3.6 TraceProfiler Ingestion, Evidence & Common Infrastructure (`Target-MAS-Dataset-main/`)

| File | Lines | Key Symbols & Role |
| :--- | ---: | :--- |
| `common/agent_runner.py` | 435L | `create_groq_llm_for_agent`, `create_crew_agent`, `run_agent_task`; shared Groq runner for all 11 MAS datasets. |
| `common/api_key_manager.py` | 231L | `get_key_for_workflow`, `get_key_for_agent`, `mask_key`; Groq slot assignment. |
| `common/settings.py` | 260L | `get_groq_api_key`, `get_groq_model`, Arize Phoenix configuration. |
| `common/metrics.py` | 248L | `AgentMetric`, `WorkflowRunRecord`, `MetricsTracker`. |
| `common/tracing.py` | 342L | `init_phoenix`, `WorkflowRunTracker`, `setup_tracing`; Arize Phoenix / OpenInference OTEL setup. |
| `common/validation.py` | 504L | Pydantic output schemas & JSON extractor shared by benchmark workflows. |
| `evidence_aggregation/__init__.py` / `aggregator.py` / `schema.py` / `validators.py` | 16 / 804 / 230 / 126L | `EvidenceAggregator`, `WorkflowDefinition`, `EvidenceValidator`. |
| `ingestion/__init__.py` / `agent_extractor.py` / `ast_parser.py` / `context_generator.py` / `orchestrator.py` / `workflow_analyzer.py` | 79 / 575 / 640 / 207 / 234 / 826L | TraceProfiler static AST analyzer & batch ingestion pipeline for benchmark repos. |
| `mcp_server/__init__.py` / `server.py` / `tools.py` | 9 / 193 / 822L | Legacy TraceProfiler MCP server exposing `list_workflows`, `get_workflow_graph`, `get_latency_metrics`, etc. |
| `schemas/__init__.py` / `workflow_context_schema.py` | 85 / 1159L | Unified TraceProfiler workflow context schema. |
| `tools/convert_traces_to_csv.py` | 385L | `TraceToCSVConverter`; converts JSON execution traces into CSV tables. |
| `main.py` / `generate_dummy_data.py` / `ARCHITECTURE.md` / `requirements.txt` | — | Target-MAS CLI runner (`cmd_list`, `cmd_run`), synthetic data generator, architecture docs & deps. |

### 3.7 React + PixiJS Frontend (`Target-MAS-Dataset-main/frontend/src/` — 44 Files)

| File | Lines | Component / Purpose |
| :--- | ---: | :--- |
| `App.tsx` / `main.tsx` / `vite-env.d.ts` / `testSetup.ts` | 135 / 11 / 11 / 1L | Root app shell switching 6 tabs (`office`, `experiments`, `quality_lab`, `performance_review`, `reports`, `enterprise`) plus hosted `AWO_API_KEY` unlock bar. |
| `styles/tokens.css` / `styles/global.css` | 40 / 154L | Retro warm-paper pixel design tokens (`--bg-cream`, `--ink-primary`, `--accent-gold`, `.pixel-panel`, `.pixel-btn`, `.mono`). |
| `types/workplace.ts` / `types/enterprise.ts` | 266 / 141L | TypeScript interfaces for dynamic `DynamicSessionBundle`, 7 `OptimizationDimension` lenses (incl. `context_bloat`), `context_audit` bundle, & Enterprise control plane. |
| `services/api.ts` / `services/apiConfig.ts` / `services/staticMode.ts` / `services/sound.ts` | 168 / 75 / 367 / 49L | REST API client (`/api/v2/sessions*` + `ApiHttpError`), Cloud Run/Render URL/WS/auth header helpers, static demo fixtures, retro WebAudio SFX. |
| `store/workplaceStore.ts`, `store/socketClient.ts`, `store/traceSimulator.ts` | 490 / 76 / 148L | Dynamic Zustand store loading exclusively from `/api/v2/sessions*` + global `WS /ws/enterprise` auto-sync, trace replay & audio engine. |
| `components/Header.tsx`, `components/ErrorBoundary.tsx`, `components/ActivityFeed.tsx`, `components/AgentInspector.tsx`, `components/DimensionLensBanner.tsx`, `components/DimensionToolbar.tsx`, `components/TraceSimulationBar.tsx` | 190 / 56 / 83 / 232 / 94 / 74 / 104L | Dynamic Codebase selector with delete/connect controls, 7-dimension toolbar (`6. Caching / KV`, `7. Context Bloat`), Inspector w/ targeted candidates & diffs, and simulation playback bar. |
| `components/enterprise/LivePipelineStream.tsx` | 250L | Live 6-stage visual pipeline stepper (`1. Ingest`..`6. Diffs & Gate`) + `WS /ws/enterprise` telemetry stream filtered by source (`Drop UI`, `MCP Agent`, `Proxy API`, `GitHub PR`). |
| `components/enterprise/DropAnythingPanel.tsx` | 557L | **Option 1 UI**: Multi-file / folder (`webkitdirectory`) / `.zip` drag-and-drop uploader, smart filename inference, Trace Analyst recipes, diff viewer, and `View in 2D Office ->` action. |
| `components/enterprise/AgentSkillMcpPanel.tsx` | 372L | **Option 2 UI**: Remote/local MCP config tabs (Antigravity, Cursor, Claude Code, Windsurf), `SKILL.md` download, 4-Tier Gate tester wired directly into session verification. |
| `components/enterprise/ProxyAndPrPanel.tsx` | 332L | **Option 3 UI**: Python/TS/cURL 1-line integration snippets, Live Proxy Playground spawning agents into the 2D Office, and GitHub PR Cost Linter. |
| `office/OfficeCanvas.tsx`, `office/agentSprite.ts`, `office/dimensionMapper.ts`, `office/officeAnimations.ts`, `office/officeLayout.ts`, `office/officeScene.ts`, `office/officeStations.ts` | 210 / 177 / 291 / 191 / 246 / 146 / 283L | PixiJS 2D animated retro office supporting dynamic agent counts (`1..N`), 7-dimension overlays (`context_bloat` `BLOAT -XX%` badges, `caching` KV pills, pruned packets, parallel clusters, model tiers). |
| `pages/EnterprisePage.tsx`, `pages/OfficePage.tsx`, `pages/ExperimentsPage.tsx`, `pages/QualityLabPage.tsx`, `pages/PerformanceReviewPage.tsx`, `pages/ReportsPage.tsx` | 313 / 271 / 622 / 435 / 259 / 136L | Control plane KPIs & 3 options, dynamic 2D Office, Human Gate approval + diffs, 4-tier Quality Lab, Pareto charts, and Markdown/JSON/**Deep Context Audit** report tabs. |
| `office/__tests__/officeLayout.test.ts`, `store/__tests__/workplaceStore.test.ts`, `pages/__tests__/ExperimentsPage.test.tsx`, `pages/__tests__/EnterprisePage.test.tsx`, `pages/__tests__/DynamicOffice.test.tsx` | 102 / 202 / 169 / 126 / 239L | Vitest suites (**5 files, 14 tests** passing). |

### 3.8 The 11 Target-MAS Benchmark Workflows & `Target-MAS-Dataset-main/tests/`

All 11 workflows under `Target-MAS-Dataset-main/Agents/` execute isolated CrewAI pipelines strictly on `GROQ_API_KEY_1..20`:
1. `contract_review` (12 files: `workflow.py`, `intake`, `clause_extraction`, `clause_mapping`, `policy_interpretation`, `risk_ambiguity`, `deviation`, `consistency`, `evidence_validation`, `review`, `final_report`, `__init__.py`)
2. `customer_support` (7 files: `workflow.py`, `ticket_classification`, `policy_retrieval`, `issue_investigation`, `resolution`, `resolution_verification`, `response_drafting`)
3. `expense_reimbursement` (9 files: `workflow.py`, `receipt`, `normalize`, `amount`, `category`, `duplicate`, `policy`, `exception`, `review`)
4. `incident_triage` (8 files: `workflow.py`, `intake`, `classification`, `symptom`, `severity`, `runbook`, `remediation`, `review`)
5. `inventory_replenishment` (8 files: `workflow.py`, `intake`, `demand_forecast`, `stock_policy`, `supplier`, `replenishment_planning`, `review`, `__init__.py`)
6. `invoice_processing` (9 files: `workflow.py`, `invoice_extraction`, `invoice_validation`, `po_matching`, `duplicate_detection`, `policy_compliance`, `exception_analysis`, `approval_recommendation`, `final_review`)
7. `market_research` (10 files: `workflow.py`, `planning`, `product`, `pricing`, `profile`, `comparison`, `feedback`, `evidence`, `fact_check`, `synthesis`)
8. `order_fulfillment_synthetic` (9 files: `workflow.py`, `order_intake`, `inventory_check`, `fraud_screen`, `tax_classify`, `carrier_routing`, `invoice_tag`, `fulfillment_summary`, `__init__.py`)
9. `procurement_supplier_selection` (10 files: `workflow.py`, `quotation_analysis`, `supplier_profile`, `cost_comparison`, `delivery_analysis`, `supplier_risk`, `contract_analysis`, `weighted_evaluation`, `selection_recommendation`, `final_review`)
10. `recruitment_screening` (10 files: `workflow.py`, `intake`, `job_criteria`, `qualification`, `evidence_mapping`, `experience_assessment`, `missing_evidence`, `review`, `recruiter_summary`, `__init__.py`)
11. `sales_lead_qualification` (8 files: `workflow.py`, `lead_enrichment`, `intent_analysis`, `lead_fit`, `lead_scoring`, `opportunity_assessment`, `next_action`, `final_review`)

And **33 test files** in `Target-MAS-Dataset-main/tests/` (**229 unit/integration tests** + **3 `@pytest.mark.smoke` live tests**): `test_agent_consolidation.py`, `test_agent_identification.py`, `test_api_key_manager.py`, `test_api_workplace.py`, `test_ast_analyzer.py`, `test_behavioral_equivalence_3layer.py`, `test_candidate_review_approval.py`, `test_code_evidence.py`, `test_context_preparation.py`, `test_contract_review.py`, `test_data_handoff.py`, `test_dataset_generator.py`, `test_deterministic_logic.py`, `test_dimension_evaluation_ragas_pareto.py`, `test_evidence_aggregation.py`, `test_fixed_historical_baseline_subprocess.py`, `test_inventory_replenishment.py`, `test_live_execution_and_quality_eval.py`, `test_local_subprocess_execution.py`, `test_mcp_tools.py`, `test_mocked_workflows.py`, `test_model_selection_jev.py`, `test_optimization_agent.py`, `test_per_dimension_ablation_suite.py`, `test_phase0_bugfixes.py`, `test_prompt_optimization.py`, `test_recruitment_screening.py`, `test_sandbox_execution_engine.py`, `test_shared_infrastructure.py`, `test_structural_extractor.py`, `test_structure_and_manifests.py`, `test_targeted_corrections.py`, `test_trace_to_csv.py`.

---

## 4. Core Algorithms, Formulas & Guardrails (Plain-English Deep Dive)

Every algorithm below follows one design rule: **use deterministic AST, graph theory, SQL/Pandas math, and statistical guardrails first—and only spend LLM tokens on minified diffs when deterministic checks cannot decide.**

### 4.1 Universal Ingestion, Framework Compatibility Matrix & Trace Synthesis (`awo/drop_in.py`, `awo/ingestion/*`)

`PolyglotCodeAnalyzer` (`awo/ingestion/code_analyzer.py`) converts arbitrary files into a single framework-neutral `WorkflowGraph` (`awo/ir/models.py`):

| Stack / Framework User Brings | How AWO Scans Code Static Structure | 7-Engine Plan & Auto-Diff Support | Status & Notes |
| :--- | :--- | :--- | :--- |
| **LangGraph (`StateGraph`)** | `awo/ingestion/python_parser.py` extracts `add_node(id, fn)`, `add_edge`, `add_conditional_edges`, `state["key"]` reads, and returned dict keys; `ast_forensics.py` extracts Pydantic/validator code guards, retry back-edges, blind-validator root-input reachability, and dynamic-before-static `file:line` breakpoints. | Full plan across all 7 engines + lossless LibCST diffs + Deep Context Audit. | **First-class native support.** |
| **CrewAI / PydanticAI / OpenAI Agents SDK** | Captures `*Agent(...)`, `Task(agent=..., context=[...])`, tools, purity, prompts, and legacy `AGENT_ID`/`ROLE`/`GOAL`/`BACKSTORY` modules + `ast_forensics.py` schemas & imperative rules. | Full 7-engine plan + LibCST codemods. | **First-class native support.** |
| **Plain OpenAI / Anthropic / Groq / Google GenAI / LiteLLM / LangChain / `requests` / `httpx` / `.ipynb`** | Walks AST function calls, SDK kwargs, raw HTTP `"model"` JSON payloads, notebook code cells (`_scan_ipynb_file`), intra-function variable def-use edges (`a = f(); b(a)`), compactor constants (`max_turns`, `trigger_tokens`), and retry loops. | Full 7-engine plan + LibCST codemods (incl. raw dict `"model"` swaps). | **First-class native support.** |
| **TypeScript / JavaScript** (`ai`, `@ai-sdk/*`, OpenAI/Anthropic JS, `fetch`) | `awo/ingestion/ts_parser.py` extracts model calls, system/user prompts, and async boundaries across `.ts/.tsx/.js/.mjs/.jsx/.cjs`; `ast_forensics.py` extracts Zod schemas (`z.object`, `z.enum`), `try/catch` guards, `cache_control`/`promptCacheKey`, and template-literal prefix breaks. | Full 7-engine plan + `awo/codemods/ts_codemod.py` comment-preserving patches. | **First-class native support.** |
| **Google ADK (`google.adk.agents`)** | Detects `google` imports and `*Agent(...)` / `LlmAgent(...)` calls, `name=`, `model=`, `tools=[...]`, and tool purity; `prompt_polyglot.py` + `python_parser.py` extract ADK singular `instruction=` templates & dynamic slots; `parallel_forensics.py` (`_scan_adk_edges`) automatically wires `SequentialAgent` (`control_flow`), `ParallelAgent` (`parallel_branch`, suppressed from redundant re-parallelization), and `LoopAgent` `sub_agents=[...]` orchestration edges. | Full 7-engine plan (incl. prompt optimization) + LibCST model/prompt swaps + Engine 3 parallel suppression; only `output_key=` inference uses traces or MCP if absent statically. | **First-class topology, model & prompt support.** |
| **Go / Java / Ruby / Rust / C# / PHP / Swift / Kotlin / YAML / TOML / MD / Jinja** | `awo/ingestion/prompt_scanner.py` recursively extracts YAML/JSON/TOML/Markdown/Jinja prompts (`tomllib` for `.toml`) and detects LLM model literals (`gpt-*`, `claude-*`, `gemini-*`, `llama-*`, `deepseek-*`, `mistral-*`, `qwen*`) + provider endpoints in polyglot source. | Full Pareto ROI plan + advisory diffs (IDE coding agent applies natively via Option 2). | **Supported (polyglot scan).** |
| **Unknown / Custom Framework or Trace-Only Drop** | `synthesize_graph_from_traces()` (`awo/ingestion/generic_traces.py`) reconstructs `AgentNode`s + observed `a -> b` execution edges directly from OTel `resourceSpans`, AWO Proxy spans, Target-MAS `agent_executions`, CSV, JSONL/NDJSON, or arbitrarily named `.json` trace files (`_looks_like_trace_json()`), preserving `messages`, `tool_schemas`, `tool_calls`, `session_id`, `turn_index`, `attempt_index`, and `branch_label`. | Full telemetry-driven 7-engine ROI plan (prefix LCP, dead context, turn decay, retries, branching, routing, caching). | **100% framework-agnostic.** |

- **Safe Archive & Upload Extraction (`_extract_zip_safely` in `awo/drop_in.py` & `extract_uploaded_files` in `Target-MAS-Dataset-main/api/services/enterprise_service.py`)**: Blocks `..` path traversal and drive letters, skips `SKIP_DIRS` (`.venv`, `node_modules`, `__pycache__`, `.git`), drops binary NUL-byte files, and caps uploads at **500 files / 25 MB** uncompressed.

### 4.2 Token-Minimal Indexing, Budget Packing & Sandboxed Data Analyst (`awo/indexing/*`, `awo/analyst/*`)

**Why:** Sending 500 raw JSON traces or nested 10 KB tool payloads to an LLM wastes 80–95% of input tokens and triggers context truncation. AWO treats traces like a **SQL + Pandas database**:
- **`TraceIndex` (`awo/indexing/trace_index.py` + `awo/indexing/context_index.py`)**: Normalizes traces into **6 SQLite WAL tables** (`traces`, `spans`, `nodes`, `edges`, `field_stats`, plus Engine 7's `span_context_stats` storing 6-bucket token counts, `session_id`, `turn_index`, `attempt_index`, `branch_label`, `structural_noise_ratio`, and `cache_control_wired`) without dumping raw payloads to LLMs.
- **`HybridSearchIndex` (`awo/indexing/search_index.py`)**: Scores queries using `0.70 * TF-IDF cosine + 0.30 * inverted symbol overlap` so only the Top-K relevant code/span snippets are ever retrieved.
- **`budget_packer.py` Token-Cutting Primitives**:
  - `pack_field_profiles`: Replaces massive nested objects with compact statistical profiles (`dtype`, `count`, `null_pct`, `avg_bytes`, `max_bytes`, `avg_tokens`, `nunique`, `sample_preview`).
  - `pack_json_diff`: Compares Before vs. After outputs, collapses all identical keys into `unchanged_key_count` + `identical_decision_keys`, and sends **only changed keys** (`max_chars=2400`) — cutting LLM judge tokens by 70–95%.
  - `dedupe_prompt_group`: Extracts shared instruction lines (`>= 24` chars appearing in `>= 2` agents) and shared `backstory` strings once into `shared_instructions` / `shared_backstory`.
  - `pack_agent_evidence_card`: Builds line-bounded evidence cards (`< 900`–`1800` chars) instead of raw dumps.
- **`TraceAnalyst` (`awo/analyst/trace_analyst.py` + `awo/analyst/context_recipes.py`)**:
  - **11 Zero-Token Deterministic Recipes:** 6 core (`cost_pareto`, `latency_bottlenecks`, `error_clusters`, `handoff_bloat`, `prompt_duplication_audit`, `stratified_samples`) + 5 Engine 7 context recipes (`context_bucket_attribution`, `prefix_cache_audit`, `turn_decay_audit`, `retry_blast_radius`, `branch_context_entropy`) executing pure SQL/Pandas aggregations with **zero LLM API calls**.
  - **AST-Whitelisted Sandbox (`validate_ast_safety`):** When answering custom natural-language questions, LLM-generated analysis scripts are AST-checked to allow only `{"pandas", "numpy", "math", "statistics", "json", "collections"}` and safe built-ins over read-only copies of `df_traces`, `df_spans`, `df_nodes`, `df_edges`, `df_field_stats`, and `df_span_context` (blocking I/O, `exec`, network, and unsafe attributes).

### 4.3 The 7 Optimization Engines (Exact Algorithms, Constants, Guardrails & Worked Examples)

#### Engine 1 — Prefix KV Alignment & Adaptive vCache Semantic Caching (`awo/optimizers/caching.py`, `awo/providers/cache.py`)

1. **Part A — Prefix KV Stability (`cache_prefix_<node>`):**
   - **Predicate:** For every node whose `system_prompt` length is `>= 120` chars, inspect the leading prefix slice `system_prompt[:300]` against `_VOLATILE_EARLY_RE` (`timestamp`, `current_time`, `now`, `date`, `today`, `request_id`, `trace_id`, `uuid`, `run_id`), OR check trace telemetry `ns.prefix_cacheable_ratio < 0.45`.
   - **Why:** Even one changing timestamp or request UUID at byte 0 invalidates OpenAI/Anthropic/OpenRouter KV prefix caching across 100% of calls.
   - **Formulas & Output:**
     - `cur_ratio = ns.prefix_cacheable_ratio if ns else 0.15`, `new_ratio = 0.70`, `gain_ratio = max(0.0, new_ratio - cur_ratio)`.
     - `sav_1k = (estimate_cost_usd(cur_model, mean_pt, 100) - estimate_cost_usd(cur_model, mean_pt, 100, cached_tokens=int(mean_pt * gain_ratio))) * 1000.0`.
     - `estimated_latency_reduction_pct = round(gain_ratio * 22.0, 2)`, `confidence = 0.84`, `risk_level = "low"`, `requires_shadow_validation = False`.
     - Emits `prefix_canonicalize` codemod moving volatile fields to the tail user message and setting `enable_cache_control = (provider == "openrouter")`.

2. **Part B — Adaptive vCache Threshold Sweep (*Schroeder et al., MLSys 2025* — `calibrate_vcache_threshold`, `cache_semantic_<node>`):**
   - **Why:** Fixed thresholds (e.g., `0.88` or `0.92`) either leave valid paraphrase cache hits on the table or cause silent semantic false hits that flip business decisions.
   - **Causal Sweep Algorithm (over nodes with `>= 4` dynamic user prompt samples):**
     1. Deduplicate exact matches causally ($j < i$) by `SHA-256(text)` (`exact_mask[i] = True`).
     2. Compute `_entity_signature(text)` = `(sorted_numbers_ids_dates_uuids_currency, sorted_negations)` where negations include `not|no|never|except|without|reject|deny|false|exclude|prohibit`.
     3. Build causal TF-IDF `(1, 2)`-gram `sublinear_tf=True` cosine matrix over all trace texts.
     4. For each candidate threshold $\tau \in \{0.80, 0.84, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99\}$:
        - Match each non-exact request $i$ to the highest-similarity prior call $j < i$ such that `_entity_signature(j) == _entity_signature(i)` and $\text{sim}(i, j) \ge \tau$.
        - Whenever historical `outputs` exist, verify each matched pair `(outputs[j], outputs[i])` is **not** a false hit via `compute_tier1_equivalence` (`decision_flips == 0` AND `score >= 0.80`) AND `compute_tier2_cosine >= 0.75`.
        - Compute exact one-sided 95% **Clopper-Pearson upper error bound** $\hat{u}(\tau) = \text{clopper\_pearson\_upper\_error}(\text{false\_hits}, \text{sem\_only}, \alpha=0.05)$.
     5. **Certification & Fallback Policy:**
        - **Certified Semantic (`vcache_certified=True`):** Pick lowest $\tau^*$ with `false_hits == 0`, `sem_only > 0`, and $\hat{u}(\tau^*) \le 0.05$ (`requires_shadow_validation=False`).
        - **Uncertified Candidate:** If zero false hits exist (`N` too small for $\hat{u} \le 0.05$), pick lowest zero-error $\tau \ge \text{default\_threshold}$ (`0.88`) with `requires_shadow_validation=True`.
        - **Safe `exact_only` Downgrade:** If **every** $\tau \in [0.80..0.99]$ incurs $\ge 1$ false hit, downgrade cleanly to `selected_threshold=1.0`, `cache_mode="exact_only"` (`0` false-hit risk).
     6. Emits `cache_semantic_<node>` only if total `hit_rate >= 0.08` (`estimated_latency_reduction_pct = hit_rate * 92.0`).

> **Worked Example 1 (`acme_invoice_pipeline` + 80-call `support_classifier`):**
> - *Prefix Alignment on `intake_parser`:* `system_prompt` opens with `"Today is {current_date}. Extract..."` (`180` tokens, `prefix_cacheable_ratio=0.15`). `_VOLATILE_EARLY_RE` matches `current_date` inside `[:300]`. Reordering `{current_date}` to the user tail raises cached fraction from `0.15 -> 0.70` (`+99` cached tokens/call) and yields `latency_reduction = (0.70 - 0.15) * 22 = 12.1%`.
> - *Adaptive vCache Sweep on `support_classifier`:* Suppose 80 paraphrased billing inquiries produce `20` exact duplicates and `60` entity-locked paraphrases (`"Check refund INV-101"` vs `"Can I check status of refund INV-101?"`, same entity signature `("inv-101",)`). Any request saying `"Do NOT refund INV-101"` carries `"not"` in `_entity_signature` and can **never** match `"refund INV-101"`. At $\tau = 0.88$, `sem_only = 60` matches, `false_hits = 0`, and Clopper-Pearson gives $1 - 0.05^{1/60} = 0.0487 \le 0.05$. Engine 1 certifies $\tau^* = 0.88$ (`vcache_certified=True`, `hit_rate = 80/80 = 100%` or e.g. `25/80` exact+semantic -> `requires_shadow_validation=False`). Conversely, if $\tau \le 0.99$ ever hits 1 decision flip, `calibrate_vcache_threshold` immediately outputs `selected_threshold = 1.0`, `cache_mode = "exact_only"`.

---

#### Engine 2 — Arch-5 Universal Deterministic Model Routing & Cascade (`awo/providers/openrouter_catalog.py`, `awo/optimizers/routing_{models,shortlist,tournament,ledger}.py`, `awo/optimizers/model_routing.py`, `awo/gateway/runtime_router.py`)

Replaces static hardcoded pricing tables and brittle heuristics with **Dual-Mode Hybrid Routing (Arch 5)**:

1. **Layer 0 — Live OpenRouter Catalog Sync & Quantization (`openrouter_catalog.py`):**
   - Fetches `GET /api/v1/models` and targeted `GET /api/v1/models/{author}/{slug}/endpoints` (capped at `<= 15` candidate slugs when live telemetry enabled), persisting into WAL SQLite `awo_model_catalog_cache` and `awo_model_endpoint_cache` (`TTL = 86400s`, `bucket_epoch = now - (now % ttl)`).
   - **Telemetry Noise Quantization (eliminates jitter churn):**
     - Latency: `quantize_latency_ms(sec) = round(sec * 1000 / 100) * 100` ms (`100 ms` buckets, null-safe).
     - Throughput: `quantize_tps(tps) = round(tps / 10) * 10` TPS (`10 TPS` buckets).
     - Uptime: `quantize_uptime_pct(u) = floor(u * 100 if u <= 1.0 else u)` integer `%`.
   - Computes canonical `catalog_hash = SHA-256(sorted specs by (canonical_slug, model_id))`.

2. **Layer 1 — DAG-Aware Workload Profiler, Optional JEV & 9 Hard Filters (`routing_shortlist.py`):**
   - **`score_deterministic_complexity(node, stats, in_retry_cycle, fan_in)`:**
     Starts at `0.45`: `-min(0.22, simple_hints * 0.06)` (only if `hard_hints == 0`), `+min(0.32, hard_hints * 0.12)`, `+0.12` if `tools >= 2` (else `-0.05` if `tools == 0`), `+0.10` if `is_validation_gate`, `+0.08` if `in_retry_cycle` (via Tarjan SCC), `+0.06` if `fan_in >= 2`, `-0.10` if `mean_c <= 220` (or `+0.15` if `mean_c >= 900`), `-0.08` if `output_determinism_score >= 0.70`; clamped to `[0.05, 0.95]`. Bands: `low` (`<= 0.42`), `medium` (`<= 0.65`), `high` (`> 0.65`).
   - **Cached JEV Fast-Pass:** If `policy.enable_jev_profiler` and `jev_caller` is active, looks up `node_fingerprint_hash = SHA-256(node_id|kind|gate|sys[:1200]|goal[:300]|schema|tools)[:24]` in `awo_jev_profile_cache` before calling `typesafe/jev-1.14` (`temperature=0`, cached on return).
   - **Post-Bloat Coupling:** Uses `effective_prompt_tokens` supplied by Engine 7 (`max(128, raw - waste)`), and sets:
     $$\text{required\_context\_tokens} = \max\left(1024,\; \lceil 1.25 \cdot \max(\text{raw\_p}, \text{eff\_p})\rceil + \max(\text{mean\_c}, 256)\right)$$
     $$\text{required\_max\_output\_tokens} = \max(128,\; \lceil 1.25 \cdot \text{mean\_c} \rceil)$$
   - **9 Hard Eligibility Filters (`filter_eligible_models`):** Rejects any model with: (1) negative pricing (`< 0`, e.g., `openrouter/auto`), (2) `expiration_date <= now + 14d`, (3) insufficient `context_length`, (4) insufficient `max_completion_tokens`, (5) missing required `input_modalities` / `"text"` output, (6) missing `"tools"` in `supported_parameters` when `requires_tools`, (7) missing `{"structured_outputs", "response_format"}` when `requires_structured_output`, (8) missing `"reasoning"` when `requires_reasoning`, (9) `require_zdr and not zdr_supported` or `endpoint_status == "down"` or `uptime_pct_q < 95%`.

3. **Layer 2 — Top-`K=5` 2D Pareto-Band Shortlist (`curate_pareto_shortlist`):**
   - Computes exact weighted cost per 1,000 calls using post-bloat effective tokens and cached-read share:
     $$\text{cost}_{1k}(M) = 1000 \cdot \Big( \text{eff\_p} \cdot (1 - r_{\text{cache}}) \cdot P_{\text{in}} + \text{eff\_p} \cdot r_{\text{cache}} \cdot P_{\text{cache}} + \text{mean\_c} \cdot P_{\text{out}} \Big)$$
   - Partitions eligible models into exact 2D non-dominated layers over `(round(cost_1k, 4), p50_ms_q)` and deterministically selects up to `K = 5` roles: `cheapest_viable` (`rank 0`), `budget_balanced` (`30th pct`), `mid_tier` (`60th pct`), `speed_leader` (lowest latency with `cost_1k <= 1.05 * baseline`), `baseline`, and `pareto_fill`, breaking ties strictly by `canonical_slug`.

4. **Layer 3 — Stratified Shadow Tournament & Closed-Form 1-Hop Cascade (`routing_tournament.py`):**
   - **4-Strata Deterministic Sampler (`select_stratified_samples`, `N=15`):** Deduplicates spans by `SHA-256(canonical_input)` and allocates up to `4` edge/tool/retry/error spans, `4` top-quartile complex spans, `4` IQR typical spans, and `3` bottom-quartile short spans, ordered deterministically by `SHA-256(node_id:span_id:canonical_input)`.
   - **Budget & Gate Enforcement:** Caps total node evaluation spend at `\$0.15/node` (skipping candidates if remaining budget cannot fund `>= 5` samples). Every candidate runs through `VerificationGate` (`min_tier0_pass_rate=1.0`, `min_tier1_score=0.80`, `max_decision_flips=0`, `min_tier2_cosine=0.78`) plus `measured_p90_ms <= 1.15 * baseline_p90_ms`.
   - **Closed-Form 1-Hop Cascade (*Dekoninck et al., ICML 2025*):** Let `strong` be the **cheapest `0`-flip verified direct model** (falling back to baseline only if none exists). For any cheaper failing candidate with sample failure rate $0 < e = \frac{k_{\text{fail}}}{N} \le 0.35$:
     $$C_{\text{casc}} = C_{\text{fast}} + e \cdot C_{\text{strong}}, \qquad L_{p90,\text{casc}} = \begin{cases} L_{p90,\text{fast}} & e < 0.10 \\ L_{p50,\text{fast}} + L_{p90,\text{strong}} & e \ge 0.10 \end{cases}$$
     Admitted with `0` net flips iff $C_{\text{casc}} < 0.98 \cdot C_{\text{ref}}$ and $L_{p90,\text{casc}} \le 1.15 \cdot L_{p90,\text{base}}$.
   - **Total-Order Objective Ranking (`_rank_key`):**
     - `cost_first` (default, emits OpenRouter `:floor` metadata): `(round(cost_1k, 4), is_cascade, round(p90/100)*100, -tps_q, canonical_slug)`
     - `latency_first` (`:nitro`): `(round(p90/100)*100, -tps_q, round(cost_1k, 4), is_cascade, canonical_slug)`
     - `balanced_pareto`: `(-round(0.5 * cost_delta_pct + 0.5 * lat_delta_pct, 1), round(cost_1k, 4), is_cascade, canonical_slug)`

5. **Layer 4 — Content-Addressed Hysteresis Pinning (`routing_ledger.py`) & Sub-`5ms` Proxy (`runtime_router.py`):**
   - Keys `awo_routing_pins` by `(workflow_hash, node_id, policy_hash)`.
   - **Forced Eviction:** Immediately replaces pin on `evicted_deprecated` (missing or `<= 14d` expiry), `evicted_constraint` (down/low uptime/ZDR/latency ceiling broken), or `evicted_regression` (`pinned_trial_flips > 0`).
   - **Anti-Churn Hysteresis:** If existing pin $M_{\text{pin}}$ remains healthy, holds $M_{\text{pin}}$ (`pin_action="held"`) unless a challenger achieves `0` flips, $\frac{\text{cost}(M_{\text{pin}}) - \text{cost}(M_{\text{new}})}{\text{cost}(M_{\text{pin}})} \ge 0.15$ (`15%`), AND paired bootstrap `cost_ci95_low > 0` (`pin_action="switched_margin"`).
   - **Cold-Start Shortlist Fallback:** When no traces/shadow runner exist yet, routes `low -> cheapest_viable`, `medium -> cascade_route(0.15)`, `high -> mid_tier` only if `< 0.75 * current_cost_1k`.
   - **Runtime Router (`runtime_router.py`):** Resolves `< 5ms` WAL pins first; otherwise runs `choose_routed_model` requiring tool/schema support and `>= 15%` savings, injects native OpenRouter `models: [primary, *fallback_chain[:2]]` + `zdr=True`, and triggers 1-hop cascade escalation deterministically on `empty_output`, `schema_parse_error`, or `tool_call_invalid`.

> **Worked Example 2 (`intake_parser`, post-Engine-7 tokens `eff_p=600`, `mean_c=120`, `cache_read=0.35`, `baseline_p90=1400 ms` on `openai/gpt-oss-120b`):**
> 1. *Hard Filter:* `intake_parser` sets `requires_structured_output=True`, `requires_tools=False`, `required_context_tokens = ceil(1.25 * 900) + 256 = 1381`. A candidate model missing `response_format` or expiring in `5` days (`<= 14d`) is eliminated deterministically.
> 2. *Shortlist & Tournament (`N=15`):* Pareto shortlist picks 5 candidates (`nano` `\$0.072/1k`, `mini-fast` `\$0.120/1k`, `mid` `\$0.210/1k`, `flash` `\$0.180/1k`, `baseline` `\$0.280/1k`). Suppose `mini-fast` passes all 15 samples (`0` flips, `p90=600 ms`, `cost_1k=\$0.120`), while `nano` passes 13/15 (`e = 2/15 = 0.1333`, flipping 2 edge samples).
> 3. *1-Hop Cascade vs. Direct Route:* Baseline cost `C_ref = \$0.280/1k`, cheapest 0-flip verified model `C_strong = \$0.120/1k` (`p90=600 ms`). Cascade cost of `nano -> mini-fast` is `\$0.072 + 0.1333 * \$0.120 = \$0.088/1k` (`68.6%` savings `< 0.98 * \$0.280`), with cascade `p90 = p50_nano (350) + p90_strong (600) = 950 ms <= 1.15 * 1400 ms`. Engine 2 pins `cascade_route` (`nano` primary, `mini-fast` 1-hop escalator, fallback chain in SQLite `awo_routing_pins`).
> 4. *Anti-Churn on Run #2:* If a new model later appears at `\$0.084/1k` (`4.5% < 15%` margin), `ModelRoutingLedger` returns `pin_action="held"`. Only when a challenger drops `>= 15%` below `\$0.088/1k` (`<= \$0.0748/1k`) with `0` flips and `CI95_low > 0` (or `nano` announces deprecation `<= 14d`) does the ledger switch.

---

#### Engine 3 — Arch-6 Universal Parallelization & Concurrency (`awo/optimizers/parallelization.py`, `parallel_{graph,cpm,intra,speculative}.py`, `awo/ingestion/{parallel_forensics,intra_node_forensics,timestamp_utils}.py`)

1. **Layer 1 — Tarjan SCC + Safe `control_flow` Relaxation + Scoped Bernstein + 3-State Purity (`parallel_graph.py`):**
   - **Cycle Handling (`compute_tarjan_sccs`):** Runs linear $O(V+E)$ Tarjan SCCs over `(data_flow, control_flow, parallel_branch)` edges and peels DFS retry back-edges (traversing non-conditional forward edges first), preserving cyclic and post-cycle nodes for wave scheduling.
   - **Unconditional `control_flow` Relaxation (`build_relaxed_dependency_dag`):** An edge `(u, v)` with `edge_kind == "control_flow"` and `conditional == False` is relaxed ONLY if both endpoints have inspected I/O (`_has_inspected_io`) AND zero Bernstein/shared-effect conflicts exist (`check_bernstein_pair(u, v)`). Join-preserving bypass contraction propagates downstream hard joins (`u -> nxt`) plus transitive Bernstein conflicts and `observed_execution_order` root predecessors before Kahn topological waves.
   - **Scoped Bernstein Conditions & Reducers (`_node_shared_io`):** Separates local return keys (`output_fields` -> RAW only in pure Python/ADK) from shared mutable state writes (`framework == "langgraph"`, explicit `write_fields`, or AST `state[k]=` / `self.*=` -> `WAW`/`WAR`), exempting keys bound to `Annotated[..., reducer]` (e.g., `operator.add`). Checks unordered symmetric RAW `(O_u & I_v) | (O_v & I_u)`, WAR, WAW, and `SHARED_EFFECT` across `known_impure` external mutations.
   - **3-State Tri-State Purity & ADK Wiring (`parallel_forensics.py`, `shared.py`):** Word-token boundary classifier tags every node/tool as `verified_pure` (e.g. `get_book_info` because `"book"` != `"book_"` reservation mutation), `known_impure` (e.g. `open(..., "w")` write mode, `db_write`), or `unknown_opaque` (e.g. `postprocess_text` not starting with read-only verbs). Wires Google ADK `SequentialAgent` (`control_flow`), `ParallelAgent` (`parallel_branch`, auto-suppressed from redundant parallel candidates), and `LoopAgent` across module functions and `ClassDef` methods, and uses call-bounded TS inspection stripping LLM `fetch POST` headers (`ts_parser.py`).

2. **Layer 1b — Intra-Node AST Forensics (`intra_node_forensics.py`, `parallel_intra.py` — *PopPy / Teola*):**
   - Scans function bodies for 4 single-agent concurrency bottlenecks capped cleanly at `bounded_max_concurrency = 5` (`asyncio.Semaphore(5)`, soft cap `8`):
     1. `sequential_for_loop` (`For`/`AsyncFor` calling LLM SDKs or `_HTTP_CLIENT_HINTS` I/O with `_has_loop_carried_dependency == False` and zero known-impure calls; default `900 ms` saved).
     2. `adjacent_independent_io` (`>= 2` consecutive I/O or awaited calls sharing zero local RAW/WAR/WAW variables; `350 ms * (k - 1)` saved).
     3. `background_offload` (blocking call matching `_BG_OFFLOAD_HINTS` near tail before `Return`, unused in return vars; `250 ms` saved).
     4. `nested_pool_explosion` (`ThreadPoolExecutor` / `ProcessPoolExecutor` inside `async def` or loop risking thread/GIL thrashing; `150 ms` saved).

3. **Layer 2 — Timestamp Overlap, Exact CPM Delta, Speculative Overlap & KV/Rate Guard (`parallel_cpm.py`, `parallel_speculative.py`):**
   - **Empirical Concurrency Suppression (`measure_wave_timestamp_overlap`):** Computes `overlap_ratio` across nanosecond intervals (`timestamp_utils.py`) or MCP `pair_overlaps`; suppresses any wave pair with `overlap_ratio >= 0.50` so already-parallel code yields `0` duplicate recommendations.
   - **True Critical Path Method (`compute_wave_cpm_delta`):** Computes `baseline_cpm = dag_cpm_ms(E_base)` (retaining relaxed `control_flow`, `observed_execution_order`, and wave serialization) vs `projected_cpm = dag_cpm_ms(E_proj)` (removing relaxed intra-wave edges). Rejects any wave with `< 5.0%` CPM makespan reduction.
   - **Lossless Read-Only Speculative Overlap (`analyze_speculative_branches`, *PASTE / Speculative Actions*):** For sequential edges `gate -> target` where `gate` is conditional or `is_validation_gate`, launches `target` in scratch memory iff: (1) `(payload_deps - _VERDICT_FIELDS)` is empty, (2) `target` is `verified_pure` with zero shared writes, (3) empirical gate stats satisfy `N >= 5` and `p_hit >= 0.75`, and (4) expected gain $\Delta L = p_{\text{hit}} \cdot (\text{CPM}_{\text{base}} - \text{CPM}_{\text{spec}}) \ge 5.0\%$. Computes exact discard cost $\text{extra\_1k} = (1 - p_{\text{hit}}) \cdot C_{\text{target}} \cdot 1000$ as negative USD savings (`estimated_savings_usd_per_1k_runs < 0`) isolated strictly to the **Pareto frontier** (excluded from cost-first monthly savings and MCP default waves).
   - **Rate-Limit & KV Cold-Start Escalation (`evaluate_rate_limit_and_kv_guard`):** Sets `escalated_risk = True` (`risk_level = "medium"`) whenever `fan_out >= 5` AND shared `static_prefix >= 1024` tokens, advising prefix warmup before parallel fan-out.

4. **Layer 3 & 4 — Bounded JEV/LLM Ambiguity Resolver & 4-Tier Gate:** Optional Layer 3 (`<= 4` `unknown_opaque` candidates, `<= 2,400`-char cards, `temperature=0.0`, `call_jev` confidence `>= 0.85`/`<= 0.15` fast-pass) can annotate conflict warnings, **but can NEVER stamp `verified_pure` or clear `requires_shadow_validation=True`**.

> **Worked Example 3 (Multi-Node DAG + Intra-Node Loop + Speculative Read-Only Overlap):**
> - *Case A (`acme_invoice_pipeline` wave parallelization):* `intake_parser (500 ms)` edges to both `po_matcher (1200 ms)` and `tax_validator (1100 ms)`, which join at `compliance_approver (400 ms)`. Neither `po_matcher` nor `tax_validator` writes shared state (`RAW=WAW=WAR=0`, `verified_pure`), and trace spans show `overlap_ratio = 0.0`. `dag_cpm_ms(E_base) = 500 + 1200 + 1100 + 400 = 3200 ms`; relaxing `po_matcher -> tax_validator` gives `dag_cpm_ms(E_proj) = 500 + max(1200, 1100) + 400 = 2100 ms`, saving **`1100 ms` (`34.38%` CPM reduction >= 5.0%)**.
> - *Case B (Single-Agent PopPy Loop):* `async def enrich_order(items):` calls `await client.get(url)` in a `for item in items:` loop with no loop-carried dependency. `scan_intra_node_python` emits `intra_...` (`sequential_for_loop`, `bounded_max_concurrency=5`, `estimated_saved_ms=900`, `requires_shadow_validation=True`).
> - *Case C (Speculative Pareto Trade-off):* Validation gate `fraud_screen` (`900 ms`, `N=20` historical spans, `18` passes -> `p_hit=0.90`) precedes pure read-only `carrier_lookup` (`800 ms`, `$0.001/call`, consumes only `approved` verdict). $\Delta L = 0.90 \cdot 800 = 720\text{ ms}$, discard spend $= (1 - 0.90) \cdot 0.001 \cdot 1000 = \text{+\$0.10/1k}$ runs (`estimated_savings_usd_per_1k_runs = -0.10`), surfaced only in the Pareto frontier (`speculative_pareto_candidate_ids`).

---

#### Engine 4 — Universal Polyglot Prompt Optimization, TextGrad Attribution & Grounded KV/Decode Economics (Arch 5 — `awo/optimizers/prompt_{invariants,signals,economics,eval,mutations,gepa,opt}.py`, `awo/ingestion/prompt_polyglot.py`)

Replaces regex-only compaction and heuristic 1D scoring with a 5-stage framework-agnostic architecture grounded in *GEPA*, *TextGrad*, *LLMLingua-2*, *TALE*, and *CCoT*:

1. **7-Dialect Lexer & Semantic Invariants (`prompt_polyglot.py`, `prompt_invariants.py`):**
   - `extract_polyglot_slots` locks placeholders & control blocks across Python `{var}`, Jinja2 `{{ var }}` / `{% ... %}`, JS/TS `${var}`, Go `{{.Field}}`, Mustache `{{{raw}}}`, `$VAR`, `%s`, and XML `<tag>` tags, while handling indented Python/YAML/Markdown prose lines cleanly without corrupting code/JSON fences or enums.
   - `preserves_semantic_invariants` verifies **100%** slot preservation, semantic polarity conservation (`PROHIBIT`/`REQUIRE`/`FORMAT_JSON` rather than brittle exact-word locks), numeric/percentage thresholds, quoted enum tokens, forbidden-new-capability checks, and GEPA anti-overfitting (`check_anti_overfit_entities` blocks trace IDs/UUIDs/dates from leaking into general rules).
2. **Zero-Token Multi-Task Failure Mining & Upstream Credit Assignment (`prompt_signals.py`):**
   - `detect_redundancy_metrics` flags repeated 6-grams, duplicate prose lines, repeated enum blocks, and duplicate demonstrations.
   - `extract_trace_reflection_signals` mines JSON schema failures (only when JSON is expected), tool-call argument/schema errors, code/SQL tracebacks (`_CODE_ERROR_RE`), policy/validator rejections, and high decode verbosity (`>= 300` tokens when `calls >= 5`), plus TextGrad backward blame propagation (`propagate_upstream_credit`, bounded by `MAX_CREDIT_HOPS_BOUND = 2`) linking downstream validator failures back to upstream prompts.
3. **Grounded KV-Cache Input/Decode & TTFT+TPOT Physics (`prompt_economics.py`):**
   - `resolve_model_rates` reads `CatalogSnapshot` `cache_read_price_per_token_usd` (or documented provider discounts: Anthropic `0.10x`, Gemini `0.25x`, OpenAI/OpenRouter/Groq `0.50x`) so cached prefix tokens are never billed at full uncached rates.
   - `compute_ttft_tpot_latency_delta_pct` decomposes prefill vs. decode latency (`PREFILL_TO_DECODE_SPEEDUP = 8.0`), while CCoT/TALE safety exclusion (`is_decode_verbosity_eligible`) protects validation gates, `high`-complexity reasoning, creative temperatures, and `light`-tier models on quantitative math unless verified with `0` flips.
4. **Decoupled Pareto GEPA, Chunked Reflection & SQLite Ledger (`prompt_{eval,mutations,gepa,opt}.py`):**
   - Completely excludes token count from quality (`eval_score`); uses empirical task/defect pass rates when traces/`eval_fn` exist and strict ordinal dominance offline (`MIN_SAVED_TOKENS_BOUND = 4`).
   - Scales reflection budget dynamically (`max_tokens = min(8192, max(2048, int(tok * 1.4) + 512))`), splits prompts `> 1,800` tokens into section chunks (`reflect_chunked_sync`/`async`), caches deterministic (`temperature=0.0`) reflections in WAL SQLite (`PromptReflectionLedger` -> `awo_prompt_reflection_cache`), and supports FastAPI ASGI event loops via `run_coro_safely` + async entrypoints.

> **Worked Example 4 (`invoice_processing` benchmark + multi-node upstream blame):**
> On real `invoice_processing` traces (`30` runs), `analyze_prompt_optimization` respects CCoT quantitative safety and preserves `final_review_agent_invoice` & validator gates untouched while emitting decode-verbosity & concise-output optimizations on `duplicate_detection_agent` (`\$0.05175/1k`, `23.35%` lat, `89` out tok), `exception_analysis_agent` (`\$0.096825/1k`, `24.99%` lat, `164` out tok), and `invoice_extraction_agent` (`\$0.08115/1k`, `24.87%` lat, `138` out tok). If downstream validator `compliance_gate` raises a downstream policy rejection traced 1 hop back to upstream `intake_parser`, `propagate_upstream_credit` attaches `[upstream_blame]` context to `intake_parser`'s `feedback_card` cleanly.

---

#### Engine 5 — Flag-Free, Mathematically Idempotent Agent Consolidation (Arch 5), Rule Compile & AgentPrune (`awo/optimizers/topology.py`, `awo/optimizers/consolidation_{models,barriers,combiner,dp}.py`, `awo/optimizers/agent_prune.py`)

1. **Rule-to-Code Compilation (`topo_rule_<node>`):** Fires iff `not node.is_validation_gate` AND `len(node.tools) == 0` AND (`_RULE_HINTS` regex matches OR (`call_count >= 15` AND `unique_prompt_count >= 10` AND `output_determinism_score >= 0.90` AND `completion_tokens <= 80`)). Eliminates `100%` LLM tokens/cost and `90%` latency (`requires_shadow_validation=True`).
2. **Pass-Through Pruning (`topo_prune_<node>`):** Fires iff `can_compile` AND `_PASSTHROUGH_HINTS` matches AND `prompt_tokens <= 200` AND `completion_tokens <= 120` (`100%` cost/token drop, `85%` latency drop).
3. **Compiler-Grade Exact Global Bellman DP Consolidation (`topo_consolidate_<nodes>` — ADRs `1A–5A`):**
   - **SESE Barrier Decomposition (`detect_fusion_barriers`):** Extracts maximal linear unconditional `data_flow` chains (`out_deg(u) == 1` & `in_deg(v) == 1`) split around hard barriers: `non_llm_or_excluded` (`deterministic`/`tool`/`router`), `cycle_or_hitl` (Tarjan SCCs, self-loops, HITL metadata), `validation_gate` (`is_validation_gate`, regex audit/compliance/review gates, or optional `call_jev` >= `0.70`), `side_effect_purity` (`known_impure`, mutating tools, AST `impure_calls`, or opaque non-`deterministic_*` tools), `branch_parallelism` (conditional / `parallel_branch` edges), and `role_interference` (generator-vs-critic pairs).
   - **Intrinsic Merge-Invariant Bounds $\Phi(S)$ (`1A`):** Any multi-node slice $S = [v_i..v_j]$ must satisfy all 4 intrinsic bounds (eliminating `k <= 3` window cascades and post-dedup cascades):
     1. $P_{\text{eff}}(S) + C_{\text{eff}}(S) \le \min(0.60 \cdot W_{\text{ctx}}(M^*(S)),\; 16{,}000)$, where $P_{\text{eff}}(S) = \text{tok}(\mathcal{K}(S)) + D_{\text{dyn}}(\text{head}(S))$ uses deduplicated associative canonical clauses $\mathcal{K}(S) = \bigcup \mathcal{K}(v)$ and $C_{\text{eff}}(S) = C_{\text{tail}} + 18 \cdot |O_{\text{ext}}(S) \setminus O_{\text{tail}}|$.
     2. $|\text{Tools}(S)| \le 8$ (unique pure tools across $S$).
     3. $|O_{\text{ext}}(S)| \le 16$ (outputs consumed outside $S$ or emitted by tail).
     4. $|\Omega(S)| \le 8$ (distinct cognitive objectives mapped deterministically from $\mathcal{K}(S)$).
   - **Heterogeneous Capability-Dominant Model Gating (`2A`):** Upgrades $M^*(S) = \max\text{-tier}(S)$ (from live `CatalogSnapshot` else `MODEL_PRICING_CATALOG`) and automatically blocks merges where catalog-priced $\text{Cost}_{1k}(S) \ge \sum_{v \in S} \text{Cost}_{1k}(v)$ (prevents money-losing `nano -> heavy` upgrades).
   - **Exact Global Bellman DP (`solve_chain_exact_dp`):** Minimizes lexicographic tuple `(total_J, segment_count, splits)` over **all** `0 <= i < j <= n` with:
     $$J(S) = \text{Cost}_{1k}(S) + 10^{-5} \cdot \text{Lat}_{\text{eff}}(S) + 0.0015 \cdot \max(0, |\Omega(S)| - 4)^2 + 0.0005 \cdot |\text{Tools}(S)|$$
   - **Composite Prompt Synthesis (`3A`) & Advisory Codemods (`4A`):** Defaults to zero-LLM associative clause union (`polish_with_llm=False`, 1-pass fixed point), with opt-in `polish_with_llm=True` (`max_closure_rounds = 3`, `{slot}`/`MUST`/`NEVER`/field invariant check). Emits rich advisory `consolidate_nodes` specs (`target_model`, `composite_prompt`, `required_inputs`, `required_outputs`, `unique_tools`) verified by `verify_consolidation_counterfactually` (4-Tier Gate, `0` flips). Because $\Phi(S)$ and $J(S)$ are purely intrinsic and merge-invariant, blind anonymized Pass 2 (`anon_0..`, `metadata={}`, `estimated_prompt_tokens=0`) strictly guarantees $f(f(G)) = f(G)$ (`status == "already_optimal"`, `0` candidates).
4. **AgentPrune Spatio-Temporal Pruning (`agent_prune.py` — *Zhang et al., 2024*):**
   - **Spatial Redundant Edge Pruning (`topo_edge_prune_<src>_to_<dst>`):** Scans non-conditional edges `(src, dst)` where `src` is not excluded and `not nmap[src].is_validation_gate` into multi-input joins (`in_degree(dst) >= 2`). Prunes `(src, dst)` if either: (a) BFS finds an alternate multi-hop path covering `e.fields_consumed` (or any `>= 2`-hop transitive shortcut when `fields_consumed` empty), OR (b) across `>= 4` co-occurring traces without declared `fields_consumed`, max structural identifier overlap between `src` output and `(dst_used \ other_preds)` is `< 3%` (`zero_info_broadcast`). Estimates `saved_tok = min(0.30 * dst_pt, max(40, src_out))`.
   - **Temporal Converged Round Capping (`topo_round_cap_<node>`):** Across multi-round nodes (`>= 3` spans/trace across `>= 2` traces), walks backward from the last round finding earliest $R^*$ where consecutive outputs have `compute_tier1_equivalence["decision_flips"] == 0` AND `compute_tier2_cosine >= 0.96`. Emits `rec_max = max(R*)` iff `1 <= rec_max < obs_max`, saving full late-round prompt+completion tokens and latency.

> **Worked Example 5:**
> - *Rule-to-Code:* `amount_threshold_check` (`tools=[]`, `is_validation_gate=False`, `20` traces, `determinism=0.95`, `completion_tokens=40`) compiles directly to Python (`-100%` tokens/cost).
> - *Flag-Free Idempotent Chain & Anonymized Pass 2:* A 10-node sequential chain (2 unique objectives/node, `280p/60c` each, `$0.15/$0.60`) optimizes in Pass 1 to segments bounded by `max_cognitive_objectives = 8` (and overload penalty), dropping redundant boilerplate clauses and dynamic inter-agent prompt overhead. Calling `materialize_consolidated_graph(..., anonymize_ids=True, reset_estimated_tokens=True)` produces zero metadata/flags (`metadata={}`); re-running `analyze_agent_consolidation` evaluates identical $\Phi(S_k \cup S_{k+1})$ and $J$, returning **0 candidates (`status == "already_optimal"`)**. Heterogeneous `nano (3000p) -> gpt-4o (200p)` is automatically rejected by `2A` cost gating while `final_review` gates and diamond parallel branches stay untouched.
> - *AgentPrune:* Shortcut edge `intake -> verifier` alongside `intake -> enrich -> verifier` is pruned (`topo_edge_prune_intake_to_verifier`), and a 5-round `critic` loop whose rounds `3..5` match round `2` at cosine `0.98` with `0` flips gets capped at `rec_max = 2` (`topo_round_cap_critic`, `-60%` round cost).

---

#### Engine 6 — Recursive Nested JSONPath Def-Use Projection & `ArtifactStore` (`awo/optimizers/handoff.py`, `awo/optimizers/handoff_jsonpath.py`)

1. **Top-Level Def-Use Projection (`handoff_proj_<prod>_to_<cons>`):**
   - Computes `needed = _reachable_downstream_inputs(graph, prod_id, traces)` across downstream `edge.fields_consumed`, `node.input_fields`, `span.input_payload`, and `tr.final_output`.
   - Drops `pruned = [f for f in prod.output_fields if f not in needed]` whenever `retained` is non-empty (`prune_ratio = min(0.55, len(pruned)/len(outputs))`, `tok_saved = max(20, int(cons_pt * prune_ratio * 0.45))`, `requires_shadow_validation=True`).
2. **Recursive Nested JSONPath Def-Use Projection (`handoff_nested_<prod>_to_<cons>`):**
   - `extract_jsonpath_weights` recursively computes UTF-8 byte weights at nested dict paths (`$.invoice.raw_pdf_pages`) and array element paths (`$.invoice.items[*].debug_blob`).
   - `infer_consumed_jsonpaths` extracts dotted/bracketed references from downstream `input_fields`, prompts, spans, and `tr.final_output`.
   - `find_nested_prunable_paths` flags nested unreferenced paths inside retained objects sharing referenced siblings whenever `pruned_bytes >= 256` (`tok_saved = max(60, pruned_bytes // 4)`), and `project_payload_by_jsonpaths(payload, retained_paths)` performs exact deterministic runtime filtering across nested dicts and lists.
3. **Content-Addressed `ArtifactStore` Offload (`handoff_artifact_<prod>`):**
   - Flags any runtime output key `>= 2048` bytes (`saved_toks = max(200, (max_bytes - 96) // 4)`), storing the blob under `artifact://sha256/<16-hex>` and setting `requires_shadow_validation=True` (plus `read_artifact_slice` guidance) whenever `active_fields = oversized_fields & needed_dn` is non-empty.

> **Worked Example 6 (`intake_parser -> po_matcher`):**
> `intake_parser` outputs:
> ```json
> {
>   "invoice": {
>     "vendor": "Acme Corp",
>     "amount": 4200.0,
>     "raw_pdf_pages": ["<2.8 KB base64 text>"],
>     "items": [{"sku": "A-12", "ocr_debug_boxes": [[10,20,80,95], ...]}]
>   },
>   "debug_trace": {"steps": ["... 3.1 KB ..."]}
> }
> ```
> Downstream `po_matcher` & `final_output` read only `$.invoice.vendor`, `$.invoice.amount`, and `$.invoice.items[*].sku`.
> - Top-level projection (`handoff_proj_...`) drops `debug_trace`.
> - Recursive JSONPath (`handoff_nested_intake_parser_to_po_matcher`) identifies `$.invoice.raw_pdf_pages` (`2800 B`) and `$.invoice.items[*].ocr_debug_boxes` (`512 B`) (`sum = 3312 B >= 256 B`), emitting `project_payload_by_jsonpaths` retaining `["$.invoice.vendor", "$.invoice.amount", "$.invoice.items[*].sku"]`, saving `3312 // 4 = 828` tokens per downstream call without losing any `sku` item!
> - If `debug_trace` were actively inspected downstream at `3100 B >= 2048 B`, `ArtifactStore.put()` replaces it with `artifact://sha256/9c3f1a...` (`requires_shadow_validation=True`).

---

#### Engine 7 — Deep Context-Bloat & Control-Flow Forensics (`awo/optimizers/context_{bloat,lenses_a,lenses_b,window,reasoner,candidates}.py`, `awo/ingestion/ast_forensics.py`, `awo/reports/context_audit.py`)

Operates strictly **Deterministic-First (Layer A, 0 tokens)** -> **Selective Hybrid Card Reasoning (Layer B)** -> **Bounded 3-Pass Virtual Fixed-Point Convergence & Counterfactual Gate (Layer C)**:

1. **Dynamic Topology Fingerprinting (`infer_topology_fingerprint`):** Infers 5 framework-neutral booleans (`is_multi_turn`, `has_tool_loops`, `has_retry_cycles`, `has_branching_router`, `has_code_guards`). Always executes **Lens 1** & **Lens 2**; conditionally activates **Lenses 3–6** only when relevant signals exist.
2. **Layer A — 6 Deterministic Lenses (0 LLM Tokens):**
   - **Lens 1 — Byte-Level Prefix-Cache Sabotage (`lcp_prefix_audit`):** Renders wire prompts per node (filtering `< 120`-char stub outliers when full prompts exist), computes exact byte-0 Longest Common Prefix `lcp_tokens`, majority line-hash intersection `static_mass_tokens`, and key-sorted JSON LCP `lcp_tokens_sorted`. Flags `PrefixCacheFinding` iff `(static_mass >= 1024 and lcp_tokens < 0.70 * static_mass)` OR `lcp_tokens_sorted > lcp_tokens + 128` (`non_deterministic_serialization`) OR AST dynamic-before-static interpolation (`file:line`). Computes workflow score:
     $$\text{eligibility}(n) = \min\Big(100,\; 75 \cdot \frac{\text{lcp\_tokens}}{\max(1,\text{static\_mass})} + 25 \cdot \mathbb{I}[\text{cache\_wired} \lor \overline{\text{cached}} > 0]\Big)$$
   - **Lens 2 — Causal 6-Bucket Attribution & Dead Context (`dead_context_audit`) + KV Break-Even Guard (`evaluate_cache_vs_prune`):** Attributes every span into 6 buckets (`static_instructions`, `injected_schemas_or_tools`, `retrieved_rag_or_evidence`, `conversation_history`, `runtime_data_or_tool_outputs`, `retry_feedback`). Flags any discrete block `>= 150` tokens with empirical identifier utilization $U(B) < 0.02$ and output-variance sensitivity $V(B) < 0.05$. Applies **KV Break-Even Math** against cache prefix invalidation ($I_{\text{inv}} = 512$ for mid-prefix tool schemas):
     $$\text{tokens\_stripped} \cdot P_{\text{in}} > \text{invalidated\_prefix} \cdot (0.75 \cdot P_{\text{in}}) \iff \text{tokens\_stripped} > 0.75 \cdot I_{\text{inv}}$$
     If false (`< 384` tokens saved on mid-prefix schemas), downgrades `"static_strip"` -> `"cache_safe_suffix"`; if `>= 3` unused tool schemas exist on a node, upgrades strategy to `"deferred_tool_loader"`.
   - **Lens 3 — Multi-Turn Decay, Optimal Window $W^*$, Noise, Dead Compactor & Cross-Turn Leakage (`turn_decay_audit`, `context_window.py`):** Fires when OLS slope $\ge 350$ tok/turn, structural noise ratio $\ge 0.30$ (raw JSON, Markdown pipe tables, HTML/XML, stack traces), AST dead compactor ($P_{95}(\text{history\_at\_max\_turns}) < \text{trigger\_tokens}$), or cross-turn entity leak ($\text{entities}(\text{tool\_calls}(t)) \cap \text{raw\_output}(t-1) \setminus \text{user\_input}(t) \neq \emptyset$). Calls `compute_optimal_history_window` to trace lookback lags $\Delta = k - j$ across turns and pick the **smallest $W^* \in [1..8]$ achieving $\ge 95\%$ empirical recall** (default `2`, tightening to `1` on independent `>= 3`-turn histories). Prescribes JetBrains *"The Complexity Trap"* **deterministic observation masking** beyond $W^*$ with `preserves_error_signals=True`.
   - **Lens 4 — Cyclic Retry Blast-Radius & Blind Validators (`retry_blast_radius`):** Detects graph DFS cycles (`len < 8`) and runtime node revisits. Flags cycles where replay multiplier $\frac{\sum_{w \in C} \bar{T}_p(w)}{\bar{T}_p(u_{\text{fail}})} > 1.5\text{x}$, identical-input/identical-failing-output SHA-1 `idempotent_repeat_count > 0`, `blind_validator_node` (`reads_root_input == False`), or `brittle_exhaustion_handler` (hardcoded English apology phrases).
   - **Lens 5 — Branch-Conditioned Context Entropy (`branch_variance_audit`):** Builds Branch x Context-Section matrix across nodes serving $\ge 2$ `branch_label`s; flags `>= 150`-token sections with `0%` utilization in lightweight branches and `> 0%` in heavy branches, gated by `evaluate_cache_vs_prune(..., 512)`.
   - **Lens 6 — AST Code Guard & Rule Pairing (`extract_guard_and_rule_pairs`):** Pairs Python Pydantic (`BaseModel`, `Literal`, `@model_validator`), TS Zod (`z.object`, `z.enum`), JSON schema `response_format`, and `try/except` sanitizers against imperative static rules (`MUST`, `NEVER`, `ALWAYS`, `DO NOT`, `ONLY`).
3. **Layer B — Selective Hybrid Reasoning (`context_reasoner.py`):**
   - Sends ONLY flagged findings packed by `budget_packer` into `<= 2,400`-char evidence cards (hard cap `MAX_CARDS_PER_AUDIT = 12`, `temperature=0.0`) first to TypeSafe JEV (`typesafe/jev-1.14`, trusting confidence `>= 0.85` / `<= 0.15`), then active `GeminiProvider` / `OpenRouterProvider` (`verdict` in `{REDUNDANT_WITH_CODE, PARTIALLY_COVERED, MUST_KEEP_IN_PROMPT}` and `{SAFE_TO_STRIP, COMPRESS_TO_GLOSSARY, CAUSALLY_REQUIRED}`). Offline deterministic fallback automatically protects `static_instructions` / policy/safety/compliance labels as `CAUSALLY_REQUIRED`.
   - Ranks `RemediationPrescription`s by:
     $$\text{priority\_score} = \text{expected\_tokens\_saved} \cdot \max\Big(0.2,\; 1 + \frac{\text{latency\_impact\_pct}}{100}\Big) \cdot \text{safety\_confidence}$$
4. **Layer C — Bounded 3-Pass Virtual Convergence & Counterfactual Pin Ledger (`context_bloat.py`, `context_candidates.py`):**
   - Loops up to `max_passes = 3`, calling `project_virtual_fixes()` onto cloned `(graph, traces)` between passes and stopping early on `new_findings == 0` or `incremental_token_delta_pct < 1.0%`; verifies `idempotent_remaining_findings == 0` afterward.
   - `verify_context_candidates_counterfactually()` runs shadow replay pairs through `VerificationGate` (`max_decision_flips=0`, `min_tier0_pass_rate=1.0`); any block causing a flip is **auto-reverted** and appended to `CausalPinLedger` (`causal_pin_ledger`) as `CAUSALLY_REQUIRED`.

> **Worked Example 7 (`support_react_agent` 2-pass convergence + counterfactual pin):**
> - **Pass 1 (Layer A + B):**
>   - *Lens 1:* System prompt prints `"Session started {iso_ts}"` at line 1 and serializes `tool_schemas` with unsorted keys (`lcp=40`, `lcp_sorted=1420`, `static_mass=1450` -> `eligibility=2.1%`). Flags `ctx_prefix_sabotage_support_react_agent` (`+1,410` cacheable tokens).
>   - *Lens 2:* Node carries 10 tools (`220` tokens each), `8` of which have `0%` overlap (`1,760` tokens total). Because `220 < 0.75 * 512 = 384` tokens per schema individually, each individual block triggers KV break-even caution, **and** because `8 >= 3`, Engine 7 groups them into `recommended_strategy = "deferred_tool_loader"`.
>   - *Lens 3:* `max_turns = 6` vs `trigger_tokens = 4000`, observed `P95(history at turn 5) = 2150 < 4000` -> flags `dead_compactor_detected=True`; lookback lag curve finds `W=1 -> 0.80 recall`, **`W*=2 -> 0.96 recall >= 0.95`**, masking raw JSON blobs older than 2 turns while keeping error spans intact (`preserves_error_signals=True`).
>   - *Lens 4 & 6:* Validator retries back to `intake` (`replay_token_multiplier = 2.8x > 1.5x`) -> narrows back-edge to failing node; `Pydantic Literal["refund","exchange"]` deduplicates `MUST output refund or exchange` via JEV card (`#1/12`).
> - *Virtual Projection & Pass 2:* `project_virtual_fixes` applies the canonical prefix split, removes unused tool schemas, masks history `> W*=2`, narrows retry back-edge, and removes the duplicated rule. Pass 2 scans the projected workflow -> `new_findings = 0` -> stops cleanly with `idempotent_remaining_findings = 0`.
> - *Layer C Counterfactual Guard:* Suppose shadow verification runs for a subtle tone/policy block and triggers `1` Tier-1 flip (`refund -> escalate`). `verify_context_candidates_counterfactually` immediately auto-reverts that candidate and records `CausalPinEntry(block_id=..., decision_flips=1, reason="CAUSALLY_REQUIRED: auto-reverted")`, preventing future re-stripping.

### 4.4 Cross-Engine Conflict Resolution & Pareto Frontier (`awo/optimizers/orchestrator.py`)

`OptimizationOrchestrator.build_plan()` prevents incompatible optimizations from stacking illegally:
1. **Coupled Sequential Execution (`orchestrator.py`):** Runs **Engine 7 (`analyze_context_bloat`) BEFORE Engines 2 & 4 (`build_plan` / `build_plan_async`)**, computing post-bloat `effective_prompt_tokens` and `pinned_block_ids` from `CausalPinLedger`, auto-wiring SQLite-cached `PromptReflectionLedger` reflection cleanly, and passing `CatalogSnapshot` so neither Engine 2 nor Engine 4 double-counts stripped tokens or stale cache prices.
2. **Symmetric Conflict Graph (`detect_plan_conflicts`):**
   - Any node targeted by `deterministic_compile` or `prune_passthrough` conflicts (`eliminated_node_conflict`) with all other optimizations on that node.
   - Any chain merged by `dp_chain_consolidation` conflicts (`consolidation_overlap`) with per-node `model_routing`, `parallelization`, `data_handoff`, `context_bloat`, `prompt_optimization`, `caching`, and `agentprune_*` candidates touching that group; attaches `consolidation_plan` and `consolidation_status` to `OptimizationPlan`.
   - Cross-engine supersession links: `ctx_prefix_sabotage_{nid}` conflicts with `cache_prefix_{nid}` (never `cache_semantic_{nid}`); `prompt_opt_{nid}` conflicts (`prompt_prefix_overlap`) with `cache_prefix_{nid}` and `ctx_prefix_sabotage_{nid}` alongside `ctx_rule_dedup_{nid}` and `ctx_branch_scope_{nid}`; `ctx_dead_context_{nid}` and `ctx_turn_masking_{nid}` conflict with `handoff_artifact_{nid}` or field-overlapping `handoff_proj_*`.
   - Engine 5/6/3 overlaps: `agentprune_spatial_edge` (`topo_edge_prune_<src>_to_<dst>`) supersedes `handoff_proj_<src>_to_<dst>` and `handoff_nested_<src>_to_<dst>`; `handoff_artifact_<prod>` conflicts with root-overlapping `handoff_nested_<prod>_to_*`; unconditional parallel waves supersede overlapping `speculative_readonly_overlap`.
3. **Confidence-Weighted Greedy Bundle, Proportional Baseline Cap & Speculative Pareto Isolation:**
   - Separates negative-USD `speculative_readonly_overlap` from non-negative `cost_safe` candidates; ranks `cost_safe` by `-(savings_usd_per_1k * 100 + latency_reduction_pct * 0.5) * confidence`.
   - Caps combined savings greedily at `<= 100%` of each node's baseline USD budget (`rem_node_budget[n]`), scales proportional multi-node savings, excludes negative-USD speculative trade-offs from `estimated_total_monthly_savings_usd`, and computes the 3-objective **Non-Dominated Pareto Frontier** maximizing `(savings_usd_per_1k, latency_reduction_pct, -risk_rank)` where `low=0, medium=1, high=2`.

> **Worked Example 8 (Conflict Resolution + Baseline Cap on `intake_parser`, baseline cost `\$0.32/1k`):**
> Suppose `intake_parser` receives 4 candidates:
> - `ctx_prefix_sabotage_intake_parser` (`+\$0.09/1k`, `18%` lat, `conf=0.92`, `low`) -> score `8.28 + 8.28 = 16.56`.
> - `cache_prefix_intake_parser` (`+\$0.06/1k`, `12%` lat, `conf=0.84`, `low`) -> linked via `prefix_overlap` against `ctx_prefix_sabotage_intake_parser`, so greedy scheduler picks `ctx_prefix_sabotage` and blocks `cache_prefix` (zero double-counting).
> - `route_intake_parser` (`+\$0.19/1k` priced on **post-bloat `eff_p=600`** rather than inflated `raw_p=1500`, `conf=0.91`, `low`) -> accepted without overlap.
> - `cache_semantic_intake_parser` (`+\$0.12/1k`, `conf=0.85`, `low`) -> if raw node sum `\$0.09 + \$0.19 + \$0.12 = \$0.40/1k` exceeds baseline `\$0.32/1k`, the proportional cap clamps the third item to the remaining node headroom `\$0.04/1k`, guaranteeing `total_savings <= 100%` of baseline cost.

### 4.5 Lossless AST Codemods (`awo/codemods/python_codemod.py`, `awo/codemods/ts_codemod.py`)

Why LibCST instead of full-file LLM rewrites? Concrete Syntax Trees preserve every comment, docstring, whitespace, and unrelated line while rewriting only verified AST nodes:
- **Scope Tracking:** `visit_FunctionDef` / `leave_FunctionDef` + `ClassName.method` matching limits edits strictly inside the target `node_id` scope.
- **Targeted Rewrites:** `leave_Call` injects `base_url=...` (OpenAI/AsyncOpenAI/Groq) and rewrites `model="..."` SDK kwargs; `leave_DictElement` rewrites raw HTTP JSON `{"model": "..."}` dicts; `leave_SimpleString`, `leave_ConcatenatedString`, and `leave_FormattedString` swap compressed prompts while `prompt_file_patcher.py` handles external `.yaml`/`.json`/`.toml`/`.md`/`.jinja` prompt files via `apply_codemods_to_repo` (TS counterpart handles JS/TS `model:`, template strings, and `new OpenAI({ baseURL })` with `_balanced_braces` guard).
- **Safety Gate:** Every rewritten Python file must pass `ast.parse(new_source)` before generating git-compatible `unified_diff`s (rejecting invalid transforms automatically; advisory parallelization specs are cleanly skipped by LibCST for agentic/manual review).

> **Worked Example 9 (Comment-Preserving Python LibCST & TypeScript Codemod Diffs):**
> ```diff
> --- a/workflow.py
> +++ b/workflow.py
> @@ -1,6 +1,6 @@
>  # Critical SLA extractor: keep comment intact
>  def intake_parser(client, text: str):
> -    """Extracts structured invoice fields cleanly."""
> -    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": text}])
> +    """Extracts structured invoice fields cleanly."""
> +    return client.chat.completions.create(model="openai/gpt-4.1-nano", messages=[{"role": "user", "content": text}])
> ```
> ```diff
> --- a/workflow.ts
> +++ b/workflow.ts
> @@ -1,2 +1,2 @@
> -const client = new OpenAI();
> +const client = new OpenAI({ baseURL: "http://127.0.0.1:8100/v1" });
> -const res = await generateText({ model: "openai/gpt-oss-120b", prompt });
> +const res = await generateText({ model: "openai/gpt-4.1-nano", prompt });
> ```

### 4.6 4-Tier Behavioral Equivalence Gate, Clopper-Pearson & Clustered Bootstrap (`awo/evaluation/gate.py`, `awo/evaluation/equivalence.py`)

`VerificationGate.evaluate()` audits `(baseline_output, optimized_output)` `ShadowSamplePair`s before rollout:
1. **Tier 0 (`min_tier0_pass_rate = 1.0`, optional `min_tier0_ci95_low`):** Zero runtime errors; valid JSON/schema parity whenever baseline returned JSON (`0` LLM calls). Computes exact two-sided 95% Clopper-Pearson binomial lower bound `tier0_pass_ci95_low` via stdlib `math.lgamma` bisection.
2. **Tier 1 (`min_tier1_score = 0.80`, `max_decision_flips = 0`, optional `max_flip_rate_ci95_high`):** Flattens canonical JSON structures (ignoring dynamic UUID/timestamp/`_id`/`_key` fields), scores `mean(key_f1, dec_ok/dec_tot, num_ok/num_tot)` with `5%` numeric tolerance, and enforces **exact equality AND symmetrical key presence on boolean/enum decision leaves** (`(kb - ko) | (ko - kb)` — both flipped values and dropped/added decision keys count as flips). Computes one-sided upper failure bound `decision_flip_rate_ci95_high = clopper_pearson_upper_error(flip_samples, N)`. Even **1 decision flip** triggers immediate **REJECTION**.
3. **Tier 2 (`min_tier2_cosine = 0.75`):** Computes local TF-IDF `(1, 2)`-gram cosine similarity over unstructured prose (`0` LLM calls).
4. **Tier 3 (Optional, `min_tier3_judge_score = 0.75`):** `build_openrouter_judge_callable()` sends **only** `pack_json_diff(a, b, max_chars=2400)` first to TypeSafe JEV (`typesafe/jev-1.14`, accepting fast-pass confidence `>= 0.85` / `<= 0.15`), falling back to OpenRouter fast tier. `evaluate_swap_consistent_pair()` evaluates both `(A, B)` and `(B, A)` orderings (rejecting if both prefer `"A"` or disagree on equivalence), and `grey_zone_only=True` skips samples with `flips > 0` or `(tier1 >= 0.98 and tier2 >= 0.92)`.
5. **Session-Clustered Paired Bootstrap 95% CI (`paired_bootstrap_ci`):** When `cluster_id` groups multiple spans into `2 <= G < N` sessions, resamples whole session clusters (`cluster_ids`, summing each cluster before taking `(sum(base) - sum(opt)) / sum(base)`) instead of treating correlated intra-session turns as independent IID points (`clustered_bootstrap_used=True`, `cluster_count=G`).

> **Worked Example 10 (`N=20` spans across `G=5` sessions, `4` spans/session):**
> - *Passing Case:* `20/20` valid JSON (`t0_rate=1.0`, `clopper_pearson_ci(20, 20)` -> `tier0_pass_ci95_low = 0.8316`), `0` flips (`clopper_pearson_upper_error(0, 20) = 1 - 0.05^(1/20) = 0.1391`), `tier1=0.96`, `tier2=0.94`, `clustered_bootstrap_used=True, cluster_count=5` yields `cost_delta_pct=61.4%`, `cost_ci95=[56.2, 66.8]` -> **`passed=True`**.
> - *Dropped-Decision Rejection:* If sample `#7` outputs `{"risk": "LOW"}` instead of baseline `{"approved": true, "risk": "LOW"}`, symmetrical key diff `(kb - ko)` detects missing boolean leaf `approved`, increments `flips=1 > 0` -> **`passed=False`** even if cosine similarity is `0.95`.

### 4.7 Runtime Proxy, Two-Tier Semantic Cache, Pools & SHA-256 Ledger

- **Embedded & Standalone Live Proxy (`awo/gateway/runtime_router.py`, `awo/gateway/proxy.py`, `Target-MAS-Dataset-main/api/services/enterprise_service.py`):** OpenAI-compatible `/chat/completions` checks `TwoTierSemanticCache`, resolves a `RuntimeRoutePlan` via `RuntimeRouter` (`<5ms` SQLite pin lookup from `ModelRoutingLedger`, tool-safe & JSON-schema-safe live OpenRouter catalog routing requiring `>= 15%` savings, native `models: [primary, *fallback_chain]` failover arrays, and `:nitro`/`:floor`/ZDR prefs), executes 1-hop cascade escalation on `empty_output`, `schema_parse_error`, or `tool_call_invalid`, serves live `GET /v1/models` from `OpenRouterCatalogClient`, and records calls into `SessionStore` + `SavingsLedger`.
- **`TwoTierSemanticCache` (`awo/providers/cache.py`):** SQLite WAL `llm_cache` refuses caching whenever `temperature > 0.2` or `tools` are attached; otherwise checks Tier-1 `SHA-256` exact match (`compute_exact_key` keyed by `(tenant_id, model, messages, tools, response_format, temperature)`), then Tier-2 TF-IDF cosine (`threshold=0.92`, `TTL=86400s`) strictly within matching `(tenant_id, prefix_hash, response_format_hash)` and identical `_entity_signature` (numbers, IDs, dates, negation tokens). Cache hits return in `~0.5 ms` at zero upstream token cost.

> **Worked Example 11 (2-Call Runtime Proxy Trace):**
> 1. **Call #1 (`POST /v1/chat/completions`, `X-AWO-Workflow: invoice`, `X-AWO-Node-Id: intake_parser`, `response_format: {"type": "json_object"}`):**
>    - Cache misses (`MISS`). `RuntimeModelRouter.resolve` hits WAL `awo_routing_pins` in `< 5 ms`, finding pinned `fast=openai/gpt-4.1-nano` with 1-hop escalator `openai/gpt-4.1-mini` and fallback chain.
>    - Primary returns malformed non-JSON text (`schema_parse_error`). `complete_with_cascade()` immediately escalates to `openai/gpt-4.1-mini`, merges `prompt/completion/cost/latency`, returns `X-AWO-Cache: MISS`, `X-AWO-Model-Routed: openai/gpt-4.1-mini`, stores response in `llm_cache`, and appends a hash-chained row into `savings_ledger`.
> 2. **Call #2 (Identical `tenant_id`, system `prefix_hash`, `response_format_hash`, paraphrased user prompt for same invoice ID `#4092`):**
>    - Exact SHA-256 misses, Tier-2 TF-IDF cosine scores `0.95 >= 0.92` under matching `_entity_signature == (("#4092",), ())`. Returns in `~0.5 ms` with `usage.total_tokens = 0`, headers `X-AWO-Cache: HIT-semantic`, `X-AWO-Saved-USD`, and appends a `100%`-saved entry linked to Call #1's `entry_hash`.

- **`GroqPoolProvider` (`awo/providers/groq_pool.py`, `groq_slots.py`):** Parses Go-style reset headers (`parse_duration_seconds`), scores up to 20 keys by RPM/TPM headroom, auto-cools 429/TPD exhausted slots, and fails over cleanly across benchmark workers.
- **`GeminiProvider` (`awo/providers/gemini.py`):** Calls Google Gemini's OpenAI-compatible endpoint (`GEMINI_BASE_URL`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`) billed to GCP credits with loop-safe `httpx.AsyncClient` management, `AIza*` secret scrubbing, and optional OpenRouter TypeSafe JEV (`call_jev`) fast-pass when `OPENROUTER_API_KEY` is configured.
- **`OpenRouterProvider` (`awo/providers/openrouter.py`):** Routes with `provider: {"sort": "throughput"}`, wraps static system prompt blocks with `cache_control`, records `usage.cost` & `reasoning_tokens`, fast-fails immediately on HTTP `402`, and exposes `call_jev(...)` to `typesafe/jev-1.14`.
- **`SavingsLedger` (`awo/billing/savings_ledger.py`):** Appends tamper-evident SQLite rows chaining `entry_hash = SHA256(entry_id, tenant_id, workflow_id, mechanism, model_requested, model_routed, tokens_saved, baseline_cost_usd, optimized_cost_usd, saved_usd, prev_hash, created_at)`, verifies ledger integrity, and generates automated **20% gain-share invoices**.

### 4.8 Dynamic Scaling & Honest Practical Limits

- **Arbitrary Agent Count (`1..50+`):** Zero hardcoded agent counts anywhere in `awo/` IR, SQLite indexing, 7 optimization engines, or `SessionStore`. In [`officeLayout.ts`](file:///c:/Users/Chait/Downloads/Desktop/Agentic-Workflow-Optimizer-Final/Target-MAS-Dataset-main/frontend/src/office/officeLayout.ts): `0` agents renders the 3-option launchpad; `1` agent centers the desk at `(340, 290)`; `2–13` agents fill a 2–4 column grid beside the Final Review Desk; `14+` agents widen to 5 columns and dynamically increase canvas height (`190 + rows * 115`).
- **Four Intentional Safety / UX Bounds:**
  1. Browser multipart / `.zip` uploads cap at **500 files / 25 MB** (local CLI `awo drop` & local MCP `repo_path` have no upload cap).
  2. Browser trace replay snapshot in `awo_sessions` stores up to **15 traces x 25 spans** (while full `TraceIndex` SQLite analysis indexes 100% of traces/spans).
  3. Markdown audit tables highlight the **top 10–20** highest-ROI candidates (full lists live in JSON, Human Gate, and Office lenses).
  4. Above browser WebGL max texture height (`~150+` vertical desks), `OfficeCanvas.tsx` degrades cleanly to an interactive HTML card grid.

### 4.9 Target-MAS 5-Dimension Discovery (`Target-MAS-Dataset-main/optimization_agent/`)

- **Dynamic Graph & Model Filtering (`discovery.py`)**:
  - `_norm_agent_id()` strips `"agent:"` prefixes and ignores `_NON_DEPENDENCY_RELS = {"observed_execution_order", "agent_task_assignment", "function_call", "agent_invocation"}` when building transitive reachability.
  - Parallelization orders nodes by observed runtime execution rank before greedily pairing disjoint independent agents sorted by latency savings `min(lat_a, lat_b)`.
  - Model selection excludes `_HIGH_STAKES_TERMS` (`final_review`, `fact_check`, `approval`, `compliance`, `audit`, `deviation`, `legal`, `risk`, `decision`, `judge`, `synthesis`, `strateg`), prioritizes `_ROUTINE_TERMS`, and falls back cleanly on unstructured repos to non-high-stakes agents with `0 < mean_tokens <= 1500`.
- **Dimension B (Consolidation)**: 70% model context window pre/post checks (`token_budget.py`), 50% cumulative token chain segmentation (`segmentation.py`), semantic validation classifier (`validator_classifier.py`), deduplicated unified prompt generation (`prompt_combiner.py`).
- **Dimension D (Model Selection via JEV)**: Hard eligibility filter rejects unhosted/deprecated models & checks context/tools (`eligibility_filter.py`), runs 2-agent JEV LangGraph (`Agent 1` requirements -> `Agent 2` selector on `typesafe/jev-1.14` via OpenRouter first, direct TypeSafe fallback).

### 4.10 Complete SQLite WAL Schema Reference

AWO persists state cleanly across restarts, stdio MCP subprocesses, CLI invocations, and FastAPI workers inside WAL-mode SQLite (`<storage_dir>/awo.sqlite3` or `:memory:` in unit tests):

| Table Name | Primary Key | Owning Module | Stored State & Purpose |
| :--- | :--- | :--- | :--- |
| `traces` | `trace_id` | `awo/indexing/trace_index.py` | Normalized workflow runs (`workflow_id`, `source_format`, `status`, `total_latency_ms`, tokens, `total_cost_usd`, `input_hash`). |
| `spans` | `span_id` | `awo/indexing/trace_index.py` | Per-step execution telemetry (`trace_id`, `node_id`, `model_id`, `latency_ms`, `cached_tokens`, `prompt_hash`, `output_keys_json`, `output_bytes`). |
| `nodes` | `(workflow_id, node_id)` | `awo/indexing/trace_index.py` | Static AST node metadata (`framework`, `kind`, `model_id`, `source_file`, lines, `is_validation_gate`, `pure_computation`, `tools_json`, `input/output_fields_json`). |
| `edges` | — | `awo/indexing/trace_index.py` | Directed graph edges (`workflow_id`, `source_node`, `target_node`, `edge_kind`, `fields_json`). |
| `field_stats` | `(workflow_id, node_id, field_name)` | `awo/indexing/trace_index.py` | Compact payload field statistics (`dtype`, `avg_bytes`, `max_bytes`, `est_tokens`, `null_rate`, `nunique_count`, `sample_preview`). |
| `span_context_stats` | `span_id` | `awo/indexing/context_index.py` | 6-bucket Engine 7 token attribution (`static_tokens`, `schema_tool_tokens`, `rag_tokens`, `history_tokens`, `data_tool_output_tokens`, `retry_feedback_tokens`), `session_id`, `turn_index`, `attempt_index`, `branch_label`, `structural_noise_ratio`, `cache_control_wired`. |
| `llm_cache` | `exact_key` | `awo/providers/cache.py` | Two-Tier Semantic Cache keyed by `(tenant_id, prefix_hash, response_format_hash, expires_at)` storing `user_text`, `response_json`, `hit_count`. |
| `savings_ledger` | `id` (`entry_id` UNIQUE) | `awo/billing/savings_ledger.py` | Cryptographically SHA-256 hash-chained ROI & 20% gain-share billing records (`prev_hash` -> `entry_hash`). |
| `awo_activity_events` | `id` (`AUTOINCREMENT`) | `awo/engine/activity_log.py` | Secret-scrubbed cross-process telemetry tailed by `since_id` every `0.35s` to feed `WS /ws/enterprise`. |
| `awo_sessions` | `session_id` | `awo/engine/session_store.py` | Dynamic Pixel Office bundles across Drop UI, MCP, Proxy & PR Linter (`graph_json`, `stats_json`, `plan_json` incl. `context_audit`, `diffs_json`, `traces_json`, `verification_json`, `approved_candidate_ids_json`). |
| `awo_loop_sessions` | `session_id` | `awo/mcp/loop_store.py` | Stateful Black-Box MCP Instructor Loop state, rotated single-use `active_step_token`, `sandbox_workspace_id`, `waves_json`, `remediation_attempts`. |
| `awo_model_catalog_cache` | `provider` | `awo/providers/openrouter_catalog.py` | 24h TTL quantized OpenRouter `/api/v1/models` snapshot & canonical `catalog_hash`. |
| `awo_model_endpoint_cache` | `canonical_slug` | `awo/providers/openrouter_catalog.py` | 24h TTL targeted `/models/{author}/{slug}/endpoints` health/latency/throughput telemetry cache. |
| `awo_routing_pins` | `(workflow_hash, node_id, policy_hash)` | `awo/optimizers/routing_ledger.py` | Content-addressed winning model pins, `fallback_slugs_json`, `cascade_policy_json`, `verified_samples`, `pin_action` for `<5ms` proxy lookup & 15% hysteresis. |
| `awo_routing_events` | `event_id` | `awo/optimizers/routing_ledger.py` | Audit log of pin creation, holds, hysteresis switches, and deprecation/regression evictions. |
| `awo_jev_profile_cache` | `node_fingerprint_hash` | `awo/optimizers/routing_ledger.py` | Persistent cache of `typesafe/jev-1.14` (`low`/`medium`/`high`) task complexity classifications. |
| `awo_prompt_reflection_cache` | `(prompt_sha256, signals_sha256, model_id)` | `awo/optimizers/prompt_eval.py` | Thread-safe WAL SQLite cache storing deterministic (`temperature=0.0`) Engine 4 prompt reflections & rationales for reproducibility. |
| `dag_checkpoints` | `run_id` | `awo/engine/state.py` | Durable `AsyncDAGEngine` run state & Human-in-the-Loop approval checkpoints. |

### 4.11 Research-to-Code Citation Matrix

Every major heuristic risk in older optimizers is grounded directly in peer-reviewed systems/ML research (archived in `docs/PARALLELIZATION_RESEARCH_PACK.md`, `docs/MODEL_ROUTING_RESEARCH_PACK.md`, `docs/SPRINT2_OPTIMIZER_UPGRADES_RESEARCH_PACK.md`, `docs/AGENT_CONSOLIDATION_RESEARCH_PACK.md`, and `docs/PROMPT_OPTIMIZATION_RESEARCH_PACK.md`):

| Research Paper / Industry System | Core Principle Applied in AWO | Exact `awo/` Module(s) |
| :--- | :--- | :--- |
| **vCache** (*Schroeder et al., MLSys 2025*) | Entity-signature-locked adaptive causal threshold sweep certified via error bounds, falling back to `exact_only` on decision flips. | `awo/optimizers/caching.py`, `awo/providers/cache.py` |
| **FrugalGPT** (*Chen et al., 2023*) & **AutoMix** (*Aggarwal et al., 2024*) | Cheap-first execution with deterministic verifier escalation rather than blind heavyweight calls. | `awo/optimizers/routing_tournament.py`, `awo/gateway/runtime_router.py` |
| **Cascade Routing** (*Dekoninck et al., ICML 2025*) & **EquiRouter / Prediction-Decision Mismatch** (*2025–2026*) | Closed-form 1-hop cascade expected cost $C_{\text{fast}} + e \cdot C_{\text{strong}}$ verified with `0` decision flips instead of uncalibrated confidence estimators. | `awo/optimizers/routing_tournament.py`, `awo/evaluation/gate.py` |
| **UniRoute** (*Jitkrittum et al., 2025/2026*) & **LLMRouterBench** (*ACL 2026*) | Zero-hardcoding live catalog routing via `Top-K=5` Pareto curation + fixed-seed `N=15` anchor shadow tournament. | `awo/providers/openrouter_catalog.py`, `awo/optimizers/routing_shortlist.py` |
| **GraphRouter / MasRouter / PaR** (*2025–2026*) | Conditioning node routing on Tarjan cyclic membership, validation gates, fan-in, and DAG criticality. | `awo/optimizers/routing_shortlist.py`, `awo/optimizers/model_routing.py` |
| **Bernstein's Conditions** (*1966*) & **Tarjan SCC** (*1972*) | Scoped RAW/WAR/WAW + commutative `Annotated` reducer exemption + SCC back-edge peeling so cyclic graphs stay schedulable. | `awo/optimizers/parallel_graph.py`, `awo/ingestion/parallel_forensics.py` |
| **Graham's List Scheduling / CPM** (*1966/1969*) & **LLMCompiler** (*Kim et al., ICML 2024*) | Critical-path makespan delta $\Delta_{\text{CPM}} \ge 5\%$ instead of `sum(all)` latency + decoupled wave scheduling. | `awo/optimizers/parallel_cpm.py`, `awo/optimizers/parallelization.py` |
| **EvoC2F** (*Wei et al., ICML 2026*), **Plan-over-Graph** (*2025*) & **Autellix** (*2025*) | 3-state purity + mandatory Gate validation (`requires_shadow_validation`), unconditional `control_flow` relaxation, and bounded `Semaphore(5)` scheduling. | `awo/optimizers/parallel_graph.py`, `awo/optimizers/parallel_intra.py` |
| **PopPy** (*Mell et al., 2025–2026*) & **Teola** (*Tan et al., ASPLOS 2025*) | Intra-node AST loop, adjacent HTTP/LLM I/O, post-response background offload, and nested thread-pool explosion detectors. | `awo/ingestion/intra_node_forensics.py` |
| **Speculative Actions** (*Ye et al., ICLR 2026*) & **PASTE / B-PASTE** (*2026*) | Read-only lossless speculative branch overlap (`verified_pure`, `p_hit >= 0.75`, `N >= 5`) isolated as Pareto trade-offs. | `awo/optimizers/parallel_speculative.py` |
| **GEPA** (*Agrawal et al., 2025, arXiv:2507.19457*), **TextGrad** (*Yuksekgonul et al., 2025, arXiv:2406.07496*) & **TALE / CCoT** (*2024*) | Decoupled 3-objective Pareto GEPA (`PromptReflectionLedger`), TextGrad multi-hop upstream credit (`MAX_CREDIT_HOPS_BOUND=2`), KV+TTFT/TPOT physics, anti-overfit entity checks, and CCoT quantitative small-model safety guard. | `awo/optimizers/prompt_{invariants,signals,economics,eval,mutations,gepa,opt}.py` |
| **AgentPrune / GPTSwarm** (*Zhang et al., 2024–2025*) | Spatial transitive-shortcut & `<3%`-info broadcast edge pruning + temporal converged-round early stopping (`cosine >= 0.96`, `0` flips). | `awo/optimizers/agent_prune.py` |
| **The Complexity Trap** (*JetBrains Research, 2025*) | Error-preserving observation masking calibrated dynamically at empirical lookback knee $W^*$ (`>= 95%` recall). | `awo/optimizers/context_window.py`, `awo/optimizers/context_lenses_b.py` |
| **Clopper-Pearson** (*1934*) & **Cluster-Robust Bootstrap** (*Cameron & Miller, 2015*) | Pure-stdlib exact small-$N$ binomial bounds + session-clustered paired bootstrap CIs across multi-turn spans. | `awo/evaluation/equivalence.py`, `awo/evaluation/gate.py` |

---

## 5. API, WebSocket, MCP & CLI Contracts

### 5.1 Enterprise v2.1 API & WebSocket (`Target-MAS-Dataset-main/api/routes/enterprise.py` & `api/main.py`)

| Method & Endpoint | Request / Parameters | Response / Behavior |
| :--- | :--- | :--- |
| `GET /api/v2/health` | — | Service status, active provider, Groq key count, `openrouter_configured`, `gemini_configured`. |
| `GET /api/v2/pool` | — | Masked Groq pool slots (`slot_01..20`), healthy counts, `gemini` & `openrouter` config blocks & base URLs. |
| `GET /api/v2/activity` | `?limit=50&since_id=0&session_id=&source=` | `{"events": [...]}` from WAL `ActivityLog`. |
| `GET /api/v2/sessions`, `/latest`, `/{id}` | `?limit=30` | Lists / retrieves dynamic `SessionStore` bundles for 2D Pixel Office (`overview`, `baseline`, `review`, `results`, `report_bundle` incl. `context_audit` + `context_audit_markdown`, `diffs`). |
| `POST /api/v2/sessions/{id}/approve` | `{selected_candidate_ids[], risk_acknowledged_candidate_ids[]}` | Persists HITL approved scope on dynamic session and broadcasts `session_updated`. |
| `DELETE /api/v2/sessions/{id}` | — | Removes dynamic session and emits `session_deleted` WS sync event. |
| `GET /api/v2/skill` | — | `SKILL.md`, resolved `.venv` Python path, MCP JSON configs (`antigravity`, `cursor`, `claude_code`, `windsurf`), MCP tool list. |
| `POST /api/v2/scan` | `{workflow_id?, repo_path? \| source_files?}` | Canonical `WorkflowGraph` JSON + saves dynamic session (`source="drop_ui"`). |
| `POST /api/v2/optimize` | `{workflow_id?, repo_path? \| source_files?, traces_path?, provider?, monthly_run_volume}` | `graph`, `stats`, `plan` (incl. `context_audit`), unified `diffs`, `pr_markdown` + saves dynamic session. |
| `POST /api/v2/drop` | `{workflow_id?, repo_path?, traces_path?, source_files?, provider?, monthly_run_volume?, question?}` | Async `AWOOptimizer.optimize_async`: `session_id`, 6 `pipeline_steps`, `detected_files`, `graph`, `index_counts`, `diagnostics`, `question_answer`, `plan`, `diffs`, `pr_markdown`, `context_audit`, `context_audit_markdown`. |
| `POST /api/v2/drop/upload` | Multipart form: `files[]` (incl. `.zip`), `workflow_id?`, `provider?`, `monthly_run_volume?`, `question?` | Extracts & unpacks safely via `extract_uploaded_files`, infers workflow name when omitted, runs `optimize_async` (incl. Engine 7 `context_audit`), adds `uploaded_files` manifest. |
| `POST /api/v2/query` | `{workflow_id?, repo_path?, traces_path?, source_files?, recipe?, question?}` | Indexes inputs cleanly into `TraceIndex` and runs `TraceAnalyst` recipe or Q&A. |
| `POST /api/v2/verify` | `{workflow_id, candidate_ids[], samples[]}` | Runs `VerificationGate`, attaches result to `SessionStore`, emits WS sync, returns `VerificationReport`. |
| `POST /api/v2/pr-lint` | `{workflow_id?, repo_path? \| source_files?, provider?, monthly_run_volume?}` | Runs `PRLinter`, saves `"github_pr"` dynamic session, returns `{session_id, findings, passed, projected_monthly_savings_usd, markdown_comment}`. |
| `POST /api/v2/proxy/v1/chat/completions` | Chat body + headers `X-AWO-Tenant`, `X-AWO-Workflow`, `X-AWO-Agent`, `X-AWO-Policy`, `X-AWO-Simulate` | Embedded OpenAI-compatible proxy setting `X-AWO-Cache`, `X-AWO-Model-Routed`, `X-AWO-Saved-USD` and updating live Office session nodes. |
| `GET /api/v2/proxy/v1/models` & `/api/v2/proxy/stats` | Optional `?tenant_id=` | Catalog list & live cache/savings stats. |
| `GET /api/v2/savings` | `?tenant_id=default&gain_share_pct=20.0` | `summary` (incl. `chain_integrity.valid`) + `invoice`. |
| `WS /ws/enterprise` | WebSocket | Streams initial last-40 `ActivityLog` events then polls `since_id` every `0.35s` with heartbeats across Drop UI, MCP Agent, Proxy API, CLI & PR Linter. |

### 5.2 Workplace Backend & Standalone Proxy APIs

- **Workplace REST (`api/routes/*.py`)**:
  - `GET /api/health`, `GET /health` (`HEAD` supported)
  - `GET /api/workflows`, `GET /api/workflows/{workflow_id}/overview`, `GET /api/workflows/{workflow_id}/baseline?max_traces=10`, `GET /api/workflows/{workflow_id}/review`, `POST /api/workflows/{workflow_id}/approve`
  - `GET /api/agents/{workflow_id}`
  - `GET /api/experiments`, `POST /api/experiments/start`, `GET /api/experiments/{experiment_id}`, `GET /api/experiments/{experiment_id}/results`, `GET /api/experiments/{experiment_id}/events`
  - `GET /api/reports/{experiment_id}`
  - `WS /ws/experiments/{experiment_id}`
- **Standalone Proxy Gateway (`awo proxy` / `awo/gateway/proxy.py`)**:
  - `GET /health`, `GET /v1/models`, `GET /v1/awo/stats`, `GET /v1/awo/pool`, `GET /v1/awo/savings`, `GET /v1/awo/invoice`, `POST /v1/chat/completions`.
- **Hosted Remote MCP Endpoint (`Target-MAS-Dataset-main/api/main.py` & `awo/mcp/http_transport.py`)**:
  - `GET /mcp` (server metadata, requires `AWO_API_KEY` if set), `POST /mcp` (Streamable HTTP JSON-RPC 2.0: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call` supporting inline `source_files_json` with zero local install).

### 5.3 MCP Server (`awo mcp` / `awo/mcp/server.py`) & BYO Coding Agent Skill (`skills/awo-optimize/SKILL.md`)

**Default Stateful Black-Box Instructor Loop Surface (`AWO_ENABLE_LEGACY_MCP_TOOLS=0`):**
- Prompt `awo-optimize-workflow` (`prompts/list`, `prompts/get`, stdio `@server.prompt`): bootstraps the 4-phase loop cleanly in external coding agents.
1. `awo_begin_optimization(workflow_name, workspace_type="local", monthly_run_volume=100000, promotion_mode="sandbox_only", target_constraints_json?)` — Creates a WAL `LoopStore` session with single-use `step_token` and sandbox workspace ID `.awo_sandbox/<sid>`.
2. `awo_submit_observation(session_id, step_token, phase, observation_json)` — Advances `PHASE_1_DISCOVERY -> PHASE_2_TELEMETRY` (with client-side zero-raw-trace `CONTEXT_FORENSIC_PROBE_SNIPPET`) `-> [PHASE_2B_TARGETED_FETCH] -> PHASE_3_WAVE_APPLY -> PHASE_4_VERIFY / PHASE_3_REMEDIATE -> COMPLETED`, enforcing `main_repo_untouched`, `wave_index` bounds, and `FORBIDDEN_IP_TERMS` scrubbing.
3. `awo_get_session_status(session_id)` — Resumes or inspects active loop phase and pending `DirectiveEnvelope`.
4. `awo_abort_session(session_id, reason?)` — Terminates cleanly and emits sandbox cleanup instruction.
5. `awo_get_savings_report(tenant_id="default", db_path?, gain_share_pct=20.0)` — Auditable SHA-256 ledger + gain-share invoice.

> **Worked Example 12 (4-Phase Black-Box Instructor Handshake & `FORBIDDEN_IP_TERMS` Scrubbing):**
> 1. **Begin:** Coding agent calls `awo_begin_optimization(workflow_name="invoice", monthly_run_volume=100000)` -> receives `session_id="loop_a1b2c3d4"`, `step_token="tok_1"`, `sandbox_workspace_id=".awo_sandbox/loop_a1b2c3d4"`, `execution_target="read_only_main"`.
> 2. **Phase 1 (`PHASE_1_DISCOVERY`):** Agent inspects source AST locally (never sending secrets) and submits `{agents: [...], edges: [...]}` -> server rotates `step_token="tok_2"` and returns `PHASE_2_TELEMETRY` containing `LOCAL_TRACE_AGG_SNIPPET` + `CONTEXT_FORENSIC_PROBE_SNIPPET`.
> 3. **Phase 2 (`PHASE_2_TELEMETRY`):** Agent executes both read-only probe snippets locally over raw JSONL traces (computing LCP, 6 buckets, noise, duplicate retries, pair timestamp overlaps) and posts aggregated numeric JSON (`telemetry_source="aggregated_by_script"`) -> server builds `WorkflowGraph`/`OptimizationPlan` (optionally requesting `PHASE_2B_TARGETED_FETCH` for high-spend nodes) -> enters `PHASE_3_WAVE_APPLY` inside `sandbox_workspace_id`.
> 4. **Phase 3 & 4 (`PHASE_3_WAVE_APPLY` -> `PHASE_4_VERIFY` -> `COMPLETED`):** `directive_builder.py` scrubs any accidental internal names via `FORBIDDEN_IP_TERMS` (e.g., rewriting `"pareto"` or `"bernstein"` into neutral instructions). Coding agent applies edits strictly in `.awo_sandbox/loop_a1b2c3d4`, runs tests + shadow comparisons, and submits `{wave_index: 0, main_repo_untouched: true, tests_passed: true, samples: [...]}`. `VerificationGate` confirms `0` flips -> writes `SavingsLedger` + `SessionStore` -> returns `COMPLETED` (or `PHASE_3_REMEDIATE` up to `5` attempts if tests/flips fail).

**Opt-In Legacy Uploader Tools (`AWO_ENABLE_LEGACY_MCP_TOOLS=1`):**
1. `awo_scan_repo(repo_path, workflow_id?, summary_only=True)` — Compact IR avoiding prompt dumps.
2. `awo_analyze_traces(repo_path, traces_path?, workflow_id?, summary_only=True)` — Graph + trace correlation stats.
3. `awo_query_traces(repo_path?, traces_path?, recipe="cost_pareto", question?)` — Data Analyst SQL/Pandas diagnostics without dumping raw traces.
4. `awo_optimize_anything(target_path?, traces_path?, provider?, monthly_run_volume=100000, question?)` — Universal drop-anything entrypoint (`source="mcp_agent"`).
5. `awo_propose_optimizations(repo_path, traces_path?, provider?, monthly_run_volume=100000)` — 7-engine Pareto ROI plan.
6. `awo_generate_codemod_diff(repo_path, codemod_specs_json)` — Lossless LibCST/TS AST unified diffs.
7. `awo_verify_equivalence(workflow_id, candidate_ids_json, samples_json)` — 4-Tier Gate verification (`tier1_decision_flips == 0`).

### 5.4 CLI Commands (`awo/cli.py` — `awo ...`)

`scan` | `analyze` | `optimize` | `drop` | `query` | `proxy` | `savings` | `mcp`

---

## 6. Configuration, Environment Variables & Security Controls

| Env Variable | Scope & Default / Purpose |
| :--- | :--- |
| `LLM_PROVIDER` / `OPTIMIZER_LLM_PROVIDER` | Active platform provider (`"groq"` default in `AWOSettings`, `"openrouter"`, `"gemini"`, or `"auto"` choosing Gemini -> OpenRouter -> Groq). |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Google Gemini credential (`GeminiProvider`) for GCP credits (`AWOSettings` maps either key). |
| `GEMINI_BASE_URL` / `DEFAULT_GEMINI_MODEL` / `GEMINI_FAST_MODEL` | `https://generativelanguage.googleapis.com/v1beta/openai` / `gemini-2.5-flash` / `gemini-2.5-flash-lite`. |
| `OPENROUTER_API_KEY` | Optimizer / evaluator / JEV OpenRouter credential (strictly masked & scrubbed). |
| `OPENROUTER_BASE_URL` | Defaults to `https://openrouter.ai/api/v1`. |
| `DEFAULT_OPENROUTER_MODEL` / `OPENROUTER_REASONING_MODEL` | Reasoning tier (`openai/gpt-oss-120b`). |
| `OPENROUTER_FAST_MODEL` | Fast cheap tier (`openai/gpt-oss-20b`). |
| `OPENROUTER_AUTOFIX_MODEL` | Autofix / JSON repair tier (`openai/gpt-4.1-mini`). |
| `OPENROUTER_JEV_URL` / `OPENROUTER_JEV_MODEL` | `https://openrouter.ai/api/v1/systemone` / `typesafe/jev-1.14`. |
| `TYPESAFE_API_KEY` | Optional direct TypeSafe JEV fallback key. |
| `GROQ_API_KEY_1..20` / `GROQ_BASE_URL` | Strictly for Target-MAS dataset execution & Groq Pool tests (`https://api.groq.com/openai/v1`). |
| `AWO_STORAGE_DIR` / `AWO_SQLITE_DB_PATH` | SQLite storage directory (default `<repo_root>/.awo_data/awo.sqlite3`; `/tmp/awo_data` in Docker/Render). |
| `AWO_FRONTEND_DIST_DIR` / `PORT` | Built React SPA directory served by FastAPI (`api/main.py`) and listening port (`8080` in Cloud Run Docker). |
| `AWO_API_KEY` | Optional API key enforced (`X-AWO-API-Key`, `Authorization: Bearer`, `?api_key=`) on `/api/v2/*`, `/mcp`, and `/ws/enterprise`. `/health` stays open for keep-alive cron jobs. |
| `AWO_PUBLIC_URL` / `AWO_CORS_ORIGINS` / `AWO_ALLOW_RENDER_CORS` | Hosted public base URL, extra CORS origins, and `*.onrender.com` CORS toggle (`RENDER` env enables automatically). |
| `AWO_CACHE_ENABLED` / `AWO_CACHE_TTL_SECONDS` / `AWO_SEMANTIC_CACHE_THRESHOLD` | SQLite semantic cache toggles (`true`, `86400`, `0.92`). |
| `AWO_ROUTING_OBJECTIVE` / `AWO_ROUTING_TOP_K` / `AWO_ROUTING_SAMPLE_COUNT` | Engine 2 Arch-5 defaults (`cost_first`, `5`, `15`). |
| `AWO_ROUTING_BUDGET_PER_NODE_USD` / `AWO_ROUTING_HYSTERESIS_MARGIN` / `AWO_ROUTING_LATENCY_CEILING_RATIO` | Tournament cap (`0.15`), anti-churn margin (`0.15`), latency ceiling (`1.15`). |
| `AWO_ROUTING_CATALOG_TTL_SECONDS` / `AWO_ROUTING_REQUIRE_ZDR` | OpenRouter snapshot TTL (`86400`) & ZDR enforcement (`false`). |
| `AWO_SKIP_DOTENV` / `AWO_ACTIVITY_DISABLE` | Test isolation flags (`1` disables reading local `.env` or writing activity telemetry). |
| `AWO_ENABLE_LEGACY_MCP_TOOLS` | Legacy MCP uploader opt-in (`0` default exposes Instructor Loop + savings tools only; `1` enables legacy `awo_scan_repo`/`awo_optimize_anything` tools). |

**Security & Cloud Deployment**:
- `scrub_secrets()` (`awo/config.py`) redacts `gsk_*`, `sk-or-v1-*`, `sk-*`, `ghp_*`, `AIza*`, and `Bearer ...` tokens before storing events or raising HTTP errors (`EventService` + `ActivityLog` + `context_audit.py`).
- `_resolve_safe_workspace_path()` rejects parent traversal (`..`) and out-of-root absolute paths with HTTP `400`.
- `_extract_zip_safely()` and `extract_uploaded_files()` block zip-slip paths, binary NUL payloads, and oversized archives (> 500 files / 25 MB).
- **GCP Cloud Run CI/CD:** Repo-root `Dockerfile` builds Node 20 React UI + Python 3.11-slim FastAPI/MCP server on port `8080`, deployed automatically by Cloud Build trigger from `main` on `ChaitanyaJhindal/Agentic-Workflow-Optimizer-Final`.

---

## 7. Known Gotchas & Defensive Coding Rules

1. **Lazy Cross-Module Imports Break Cycles**:
   - `awo/indexing/budget_packer.py` imports `_try_parse_json`, `_flatten_canonical`, `_is_decision_leaf` from `awo.evaluation.equivalence` **lazily inside** `pack_json_diff()` / `pack_agent_evidence_card()`, because `awo/evaluation/gate.py` imports `budget_packer` at top level.
   - `Target-MAS-Dataset-main/optimization_agent/llm_client.py` imports `_parse_json_response` / `GroqConsolidationClient` **lazily inside** `call_json()` / `get_optimizer_llm_client()`, because `consolidation/__init__.py` -> `engine.py` imports `llm_client` at top level.
2. **Async FastAPI Endpoints vs `asyncio.run`**:
   - Any `async def` FastAPI route (`POST /api/v2/drop`, `/api/v2/drop/upload`, `/api/v2/query`) MUST `await opt.optimize_async(...)` or `await analyst.ask(...)` directly. Never invoke `optimize_anything()` (`asyncio.run()`) inside an active ASGI event loop.
3. **Database Path Synchronization (`explicit_project_root`)**:
   - `Target-MAS-Dataset-main/api/main.py` sets `app.state.explicit_project_root = (project_root is not None)`. Unit tests passing `project_root=tmp_path` stay isolated in `tmp_path/.awo_data`, while live servers (`project_root=None`) share root `.awo_data/awo.sqlite3` with `awo mcp`, `awo drop`, and `awo proxy` so `WS /ws/enterprise` receives external MCP tool calls in real time.
4. **Target-MAS `discovery.py` Edge & Agent Filtering**:
   - `workflow_graph` prefixes node IDs with `"agent:"` and mixes `observed_execution_order`, `agent_task_assignment`, `function_call`, and `agent_invocation` edges alongside declared dependencies. Parallelization MUST strip `"agent:"` prefixes, skip `_NON_DEPENDENCY_RELS`, and sort candidate pairs by observed execution rank so IDs match expected `PARALLEL-A-B` ordering.
   - Model selection MUST exclude `_HIGH_STAKES_TERMS` so compliance/audit agents are never routed down to lightweight models.
5. **Backward-Compatible Compact Evidence Cards**:
   - `pack_agent_evidence_card()` emits `"responsibilities"`, whereas legacy Target-MAS consolidation mocks inspect `"declared_responsibilities"`; `validator_classifier.py` preserves `"declared_responsibilities"`, and `groq_semantic_analyzer.py` keeps compact `"python_field_classification"` + `"suspect_field_profiles"` without nested dict dumps.
6. **`VerificationReport` Field Names**:
   - Exact Pydantic fields on `awo/ir/models.py::VerificationReport` are `sample_count` and `failures: List[str]` (NOT `total_samples` or `rejection_reason`).
7. **Test Environment Isolation & Artifact Hygiene**:
   - Hermetic `AWOSettings` tests must set `AWO_SKIP_DOTENV="1"` AND clear `LLM_PROVIDER` / `OPENROUTER_API_KEY` env vars before instantiating defaults.
   - Do not mutate or delete `Target-MAS-Dataset-main/reports/recruitment_screening_optimization_report.json` during discovery tests (`reports_dir=tmp_path`).
   - Clean up any `worklow_traces_csv/` folder if regenerated when running `Target-MAS-Dataset-main/tests/test_trace_to_csv.py`.
8. **TypeScript / React Folder Inputs & Vitest Imports**:
   - Spread `{...({ webkitdirectory: '', directory: '' } as Record<string, string>)}` on `<input type="file">` for strict `tsc --noEmit`.
   - Always import `describe, it, expect, beforeEach, afterEach` explicitly from `'vitest'` in frontend tests (`tsconfig.json` does not rely on global Vitest types).
9. **Engine 3 / Engine 7 Layer Isolation, ASGI Safety & MCP `FORBIDDEN_IP_TERMS` Hygiene**:
   - `awo/indexing/context_index.py` MUST NOT import from `awo.optimizers.*` at top level (`optimizers/__init__.py` -> `orchestrator` -> `context_bloat` -> `context_index` cycle); it defines a local `tiktoken` `count_tokens()` helper directly.
   - `FORBIDDEN_IP_TERMS` in `awo/mcp/directive_builder.py` MUST NOT contain bare numeric literals (e.g., `"1024"` or `"0.70"` alone) because substring matching causes false positives on normal token/byte counts; use multi-word formula phrases instead (`"static_mass >= 1024"`, `"0.70 * static"`, `"bernstein"`).
   - Both `OptimizationOrchestrator.build_plan_async()` (`awo/drop_in.py`) and `analyze_parallelization_async()` exist for ASGI routes while synchronous callers wrap async Layer 3 passes via `awo.config.run_coro_safely()`.

---

## 8. Execution, Demo & Verification Playbook

Run all commands from workspace root (`c:\Users\Chait\Downloads\Desktop\Agentic-Workflow-Optimizer-Final`) in Windows PowerShell 5.1:

```powershell
# 1. Launch Visual Workplace (FastAPI :8000 + Vite React UI :5173 -> open "Enterprise AWO v2" tab)
.\run_workplace.bat

# 2. Drop Anything via CLI (repo dir, .zip, notebook, prompts, or raw traces)
.\.venv\Scripts\python.exe -m awo drop .\any-target-repo --traces .\traces.jsonl --diff
.\.venv\Scripts\python.exe -m awo query .\traces.jsonl --recipe context_bucket_attribution

# 3. Start Standalone Proxy or MCP Server
.\.venv\Scripts\python.exe -m awo proxy --host 127.0.0.1 --port 8100
.\.venv\Scripts\python.exe -m awo mcp

# 4. Run AST Size (<= 350 lines in awo/) & Unused-Import Audit + tests_awo (86 tests)
py -3.12 -m pytest tests_awo -v --tb=short

# 5. Run Target-MAS Backend Suite (non-smoke)
Set-Location Target-MAS-Dataset-main; py -3.12 -m pytest tests -m "not smoke" -v --tb=short

# 6. Run Frontend TypeCheck, Vitest (4 files / 10 tests) & Production Build
Set-Location Target-MAS-Dataset-main\frontend; npx tsc --noEmit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm test -- --run; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; npm run build
```

---

## 9. Chronological Evolution Log

- **Phase 1 — Benchmark & TraceProfiler Foundation (`Target-MAS-Dataset-main/`)**: Constructed 11 isolated CrewAI enterprise MAS workflows (`Agents/*`), Groovy/Groq 20-key slot infrastructure (`common/*`), static AST & runtime OTel evidence ingestion (`ingestion/`, `evidence_aggregation/`, `mcp_server/`), 5-dimension LangGraph optimization discovery + JEV 2-agent model selection (`optimization_agent/`), sandbox runner, and PixiJS Retro-Office React UI (`frontend/`).
- **Phase 2 — Framework-Agnostic `awo/` Platform v2.0**: Built zero-framework core (`awo/`): 20-key header-aware `GroqPoolProvider`, configurable `OpenRouterProvider`, SQLite `TwoTierSemanticCache`, `AsyncDAGEngine` with HITL checkpoints, polyglot Py/TS code analyzers, OTel/Proxy trace collectors, 6 research-grade optimizers + conflict-resolving Pareto `OptimizationOrchestrator`, lossless LibCST/TS codemods, `IsolatedCodeSandbox`, 4-Tier `VerificationGate`, SHA-256 `SavingsLedger`, FastAPI proxy gateway, GitHub PR Linter/Creator, CLI, and MCP server (`21 passed` in `tests_awo`).
- **Phase 3 — OpenRouter Platform Switch, Token-Minimal Indexing & "Drop Anything" v2.1**: Switched optimizer/evaluator/JEV layers strictly to OpenRouter (`OPENROUTER_API_KEY`, `typesafe/jev-1.14`, live smoke verified) while maintaining 100% Groq isolation on dataset agents (`ISOLATION_HITS=0`). Eliminated raw trace/payload dumps via `TraceIndex`, `HybridSearchIndex`, `budget_packer`, and sandboxed Python `TraceAnalyst`. Added schema-free `drop_in.py`, `prompt_scanner.py`, `generic_traces.py`, `/api/v2/drop` & `/api/v2/query`, generalized `discovery.py`, removed obsolete legacy runners (`app.py`, `dashboard.py`, `.bat`), resolved circular imports & backward-compatible test schemas (**25/25 `tests_awo`**, **229/229 `Target-MAS` tests**).
- **Phase 4 — 3-Option Visual Platform, Universal Format Support & Live Telemetry Bus**: Added WAL `ActivityLog` (`awo/engine/activity_log.py`), `WS /ws/enterprise`, instrumented MCP/Drop/Proxy sources, expanded ingestion to `.zip` archives (with zip-slip/binary protection), `.ipynb` notebooks, `.toml`/`.prompt`/`.jinja`/`.j2` prompts, polyglot `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`, and arbitrary trace exports; added `/api/v2/drop/upload`, `/api/v2/skill`, `/api/v2/verify`, `/api/v2/pr-lint`, `/api/v2/proxy/v1/*`, refreshed `skills/awo-optimize/SKILL.md`, and built modular React components (`EnterprisePage.tsx`, `DropAnythingPanel.tsx`, `AgentSkillMcpPanel.tsx`, `ProxyAndPrPanel.tsx`, `LivePipelineStream.tsx`).
- **Phase 5 — Render Cloud Deployment, Remote HTTPS MCP & API Security**: Added `awo/mcp/http_transport.py` + `GET/POST /mcp` Streamable HTTP JSON-RPC 2.0 with inline `source_files_json` support (zero local Python install needed for remote coding agents), `AWO_API_KEY` guard keeping `/health` open for keep-alive crons, dynamic Render CORS (`expose_headers` for `X-AWO-*`), `apiConfig.ts` (`VITE_API_BASE_URL` host normalization + auth headers + remote/local MCP UI toggle + dynamic proxy snippets), lean `requirements-render.txt`, and 2-service `render.yaml` Blueprint.
- **Phase 6 — 100% Dynamic Zero-Hardcode 2D Pixel Office (`Current v2.1.0`)**: Added WAL `SessionStore` (`awo/engine/session_store.py`) and `dynamic_workplace_service.py` exposing `/api/v2/sessions*`, instrumented Option 1 (Drop UI/upload/scan/optimize), Option 2 (MCP `awo_scan_repo`/`awo_optimize_anything`/`awo_verify_equivalence`), and Option 3 (Live Proxy + PR Linter) to persist dynamic workflow sessions and stream `"session_updated"` events over `WS /ws/enterprise`; removed hardcoded Target-MAS benchmark loading from the frontend (`workplaceStore.ts`, `OfficePage.tsx`, `Header.tsx`, `App.tsx`) in favor of live dynamic sessions + a 3-option empty state, and added the 6th `Caching / KV` PixiJS dimension lens (**32/32 `tests_awo`**, **229/229 `Target-MAS` tests**, **5/5 frontend test suites / 14 tests**).
- **Phase 7 — Stateful Black-Box MCP Instructor <-> Sandboxed Coding Agent Executor Loop**: Implemented `awo/mcp/{loop_models,loop_store,ir_assembler,directive_builder,loop_verifier,loop_engine,loop_tools}.py`, added MCP `prompts/list`, `prompts/get` (`awo-optimize-workflow`), stdio `@server.prompt`, and `structuredContent` across HTTP & stdio transports, gated legacy upload MCP tools behind `AWO_ENABLE_LEGACY_MCP_TOOLS=1`, enforced client-side sandbox isolation (`main_repo_untouched=True`, `wave_index` & remediation cap guards), aligned `/mcp` `project_root` SQLite DB & `AWO_SKIP_DOTENV=1` isolation, hardened `FORBIDDEN_IP_TERMS`, Stage-2 prompt invariants, IR fallback cost shares, `LOCAL_TRACE_AGG_SNIPPET`, multi-agent proxy averages, and `OpenRouterProvider` loop-safe `httpx.AsyncClient` lifecycle, updated `skills/awo-optimize/SKILL.md`, `enterprise_service.py`, and `AgentSkillMcpPanel.tsx`, and verified with **36/36 `tests_awo`**, **229/229 `Target-MAS` tests**, and **5/5 frontend test suites (14 tests)**.
- **Phase 8 — Engine 7 Deep Context-Bloat & Control-Flow Forensics Optimizer (`v2.1.1`)**: Added framework-agnostic Engine 7 across `awo/`: canonical context IR extensions (`awo/ir/context_models.py`), polyglot AST forensics (`awo/ingestion/ast_forensics.py`), 6-bucket SQLite context indexer (`awo/indexing/context_index.py`), 5 zero-token forensic `TraceAnalyst` recipes (`awo/analyst/context_recipes.py`), Layer A 6 deterministic lenses + KV-Cache break-even guard (`context_lenses_a.py`, `context_lenses_b.py`), Layer B hybrid `GeminiProvider`/OpenRouter+JEV selective card reasoner (`context_reasoner.py`), bounded 3-pass fixed-point engine with `CausalPinLedger` + counterfactual Layer C gate (`context_bloat.py`, `context_candidates.py`), 8-section JSON/Markdown report (`awo/reports/context_audit.py`), zero-double-counting `OptimizationOrchestrator` conflict rules, upgraded zero-raw-trace MCP forensic probe (`awo/mcp/context_probes.py`) with expanded `FORBIDDEN_IP_TERMS`, and 7th `Context Bloat` PixiJS Office lens + `Deep Context Audit` viewer in `ReportsPage.tsx`. Audited all 80 `awo/` `.py` files (`max <= 346L`, `0` unused imports, `0` legacy imports, `0` Target-MAS isolation leaks) and verified **43/43 `tests_awo`**, **229/229 `Target-MAS` tests**, **5/5 frontend test suites (14 tests)**, and read-only benchmark audit proof on `invoice_processing`.
- **Phase 9 — Engine 3 Arch 6 Universal, Formally Safe Parallelization Engine (`v2.1.1`)**: Synthesized `docs/PARALLELIZATION_RESEARCH_PACK.md` (`83L`) and upgraded Engine 3 across modular `awo/` files (`ir/parallel_models.py`, `ingestion/{timestamp_utils,intra_node_forensics,parallel_forensics}.py`, `optimizers/{parallel_graph,parallel_cpm,parallel_intra,parallel_speculative,parallelization}.py`, `mcp/parallel_directives.py`). Added Tarjan SCC cycle peeling, Fix 1 unconditional `control_flow` relaxation, Fix 2 scoped shared-state WAW/WAR + `Annotated` reducer exemption, 3-state purity (`verified_pure`, `known_impure`, `unknown_opaque`) with call-bounded TS scanning (`ts_parser.py`) & generic trace `observed_execution_order` emission (`generic_traces.py`), nanosecond interval normalization (`runtime_collector.py`) + timestamp overlap suppression (`>= 0.50`), cycle-safe CPM delta scoring, intra-node loop/I/O/background-offload/nested-pool forensics (`max_concurrency=5`), Pareto-only lossless read-only speculative overlap (`p_hit >= 0.75`, `N >= 5`), KV cold-start risk escalation (`fan_out >= 5`, prefix `>= 1024` tokens), ASGI-safe `analyze_parallelization_async` + `build_plan_async`, and IP-safe MCP directives. Audited all 89 `awo/` `.py` files (`max <= 347L`, `0` unused imports, `0` legacy imports, `0` Target-MAS leaks) and verified **53/53 `tests_awo`** (incl. `test_parallelization_engine.py` 10-archetype suite + live `invoice_processing` benchmark check), **5/5 frontend test files / 14 tests** (`tsc --noEmit`, `vitest`, `vite build`), protected baseline SHA-256 unchanged, and **198 passed** in non-CrewAI/non-editable `Target-MAS-Dataset-main/tests`.
- **Phase 10 — Engine 2 Arch 5 Universal Model Routing, Track A Fixes & P0 Safety Hardening (`v2.1.2`)**: Synthesized `docs/MODEL_ROUTING_RESEARCH_PACK.md` (`61L`) and shipped Sprint 1 combining: (1) **Track A fixes on Engine 3** — word-token purity boundaries (`get_book_info` pure, `postprocess_text` `unknown_opaque`), HTTP-only `.get`/`.post` + `AsyncFor` + loop-carried RAW/WAR, TS raw HTTP LLM `fetch POST` exclusion, class-method scanning (`python_parser.py` & `parallel_forensics.py`), ADK `ParallelAgent` `parallel_branch` suppression, `open(..., "w")` write check, unordered Bernstein RAW, per-pair `pair_overlaps` & ISO/epoch MCP timestamps, speculative `_VERDICT_FIELDS` dep guard & exact `dag_cpm_ms` delta, `diagnostics.intra_node_findings` population, and negative-cost speculative UI/auto-approval hardening (`dynamic_workplace_service.py`); (2) **P0 safety hardening** — dropped decision keys counted as flips in Gate (`equivalence.py`), tenant/`prefix_hash`/`response_format_hash`/entity-signature isolation in `TwoTierSemanticCache` (`cache.py`), code-fence/indentation preservation & case-insensitive constraint guards (`prompt_opt.py`), validator-safe rule compilation & DP cross-model profitability (`topology.py`), `final_output` & active-consumer protection (`handoff.py`), and offline `static_instructions` protection (`context_reasoner.py`); and (3) **Engine 2 Arch 5** — `openrouter_catalog.py`, `routing_{models,shortlist,tournament,ledger}.py`, `model_routing.py`, coupled Engine 7 -> Engine 2 `orchestrator.py`, `runtime_router.py` + `proxy.py` cascade/failover, Py/TS codemod metadata, and `routing_probes.py` MCP integration. Audited all **96 `awo/` `.py` files** (`max 347L <= 350L`, `0` unused imports, `0` legacy imports, `0` Target-MAS leaks, baseline SHA-256 unchanged) and verified **59/59 `tests_awo`**, **229/229 `Target-MAS` tests** (`-m "not smoke"`), and **5/5 frontend test files / 14 tests** (`tsc --noEmit`, `vitest`, `vite build`).
- **Phase 11 — Sprint 2 Research-Backed Upgrades Across Engines 1, 4, 5, 6, 7 & Statistical Gate (`v2.1.3`)**: Synthesized `docs/SPRINT2_OPTIMIZER_UPGRADES_RESEARCH_PACK.md` (`34L`) and upgraded: (1) **Gate** (`equivalence.py` `345L`, `gate.py` `276L`, `shadow_runner.py` `149L`, `models.py` `232L`) with pure-stdlib exact Clopper-Pearson bounds & session-clustered paired bootstrap; (2) **Engine 1** (`caching.py` `294L`) with causal entity-locked **vCache** threshold sweeping & exact-only false-hit fallback; (3) **Engine 4** (`prompt_gepa.py` `280L`, `prompt_opt.py` `247L`) with trace-guided GEPA Pareto prompt evolution & per-seed reflection deduplication; (4) **Engine 5** (`agent_prune.py` `235L`, `topology.py` `238L`) with **AgentPrune** spatial shortcut/zero-info edge pruning (`topo_edge_prune_*`) & temporal round capping (`topo_round_cap_*`); (5) **Engine 6** (`handoff_jsonpath.py` `179L`, `handoff.py` `266L`) with recursive nested dict/`[*]` JSONPath def-use projection (`handoff_nested_*`, `project_payload_by_jsonpaths`); (6) **Engine 7** (`context_window.py` `110L`, `context_lenses_b.py` `334L`, `context_models.py` `229L`, `context_audit.py` `120L`) with empirical `W*` lookback window calibration (`>= 95%` recall); and (7) coupled `orchestrator.py` (`292L`), `__init__.py` (`42L`), and `FORBIDDEN_IP_TERMS` in `directive_builder.py` (`309L`). Audited all **100 `awo/` `.py` files** (`max 347L <= 350L`, `0` unused top-level imports, `0` legacy imports, `0` Target-MAS leaks, baseline SHA-256 unchanged) and verified **65/65 `tests_awo`**, **229/229 `Target-MAS` tests** (`-m "not smoke"`), and **5/5 frontend test files / 14 tests** (`tsc --noEmit`, `vitest`, `vite build`).
- **Phase 12 — Repository Hygiene & Dead-Artifact Cleanup (`v2.1.3`)**: Removed `102` redundant/stray files (~`14.6 MB`: `JEV_testing/`, duplicate `deploy/Dockerfile`, unused `frontend/public/demo-data/`, `scripts/export_static_demo_data.py`, `launch_phoenix.bat`, `run_workflow.bat`, stale `worklow_traces_csv/`), pointed `deploy/docker-compose.yml` at root `Dockerfile`, stripped unused top-level imports across `tests_awo/` (`0` remaining) and `optimization_agent/` (preserving test-patched `GroqConsolidationClient` exports), and re-verified all suites (**65/65 `tests_awo`**, **229/229 `Target-MAS`**, **5/5 frontend suites / 14 tests**, **0 unused imports** in `awo/`, `tests_awo/`, `api/`).
- **Phase 13 — Exhaustive `BRAIN.md` Single-Source-of-Truth Documentation Sync (`v2.1.3`)**: Verified every formula, threshold, conflict rule, SQLite table schema (`17` tables), and research citation directly against source files; fixed stale diagram/ADR/ADK references; added complete worked numerical & code examples across all 7 optimization engines (`1`–`7`), Orchestrator conflicts (`8`), LibCST/TS codemods (`9`), Statistical Gate (`10`), Live Proxy (`11`), and Black-Box MCP Instructor Loop (`12`), plus Master SQLite Schema Reference (Section `4.10`) and Research-to-Code Citation Matrix (Section `4.11`).
- **Phase 14 — Engine 5 Arch-5 Flag-Free, Mathematically Idempotent Agent Consolidation (`v2.1.4`)**: Authored `docs/AGENT_CONSOLIDATION_RESEARCH_PACK.md` (`76L`) and replaced the `k <= 3` DP window merger with 4 modular `awo/optimizers/` modules (`consolidation_models.py` `110L`, `consolidation_barriers.py` `230L`, `consolidation_combiner.py` `347L`, `consolidation_dp.py` `324L`) + updated `topology.py` (`131L`), `ir/models.py` (`233L`), `orchestrator.py` (`305L`), `python_codemod.py` (`285L`), `directive_builder.py` (`322L`), and `optimizers/__init__.py` (`50L`). Implements SESE barrier decomposition (Tarjan SCCs, HITL, validation/optional JEV gates, purity/opaque barriers, diamond parallelism preservation, role interference), intrinsic `Phi(S)` ceilings (`60%` ctx / `16,000` abs cap / `8` tools / `16` external outputs / `8` objectives — ADR `1A`), capability-dominant `2A` heterogeneous cost gating, associative deterministic clause-union `3A` default with bounded opt-in LLM closure (`max_closure_rounds=3`), advisory `consolidate_nodes` codemod specs (`4A`), 4-Tier Gate `0`-flip counterfactual verification, and zero-touch compatibility with `Target-MAS-Dataset-main/optimization_agent/consolidation/*` (`5A`). Audited all **104 `awo/` `.py` files** (`max 347L <= 350L`, `0` unused top-level imports, `0` legacy imports, `0` Target-MAS leaks, protected baseline SHA-256 unchanged) and verified **78/78 `tests_awo`** (incl. `13/13` in `test_agent_consolidation_engine.py` proving anonymized blind Pass-2 fixed-point convergence across chain lengths `2..10` and real `procurement_supplier_selection` & `customer_support` graphs) and **229/229 `Target-MAS`** non-smoke tests (`4` frontend test suites / `10` tests streamlined for MCP + Skill).
- **Phase 15 — Engine 4 Arch 5 Universal Polyglot Prompt Optimization, TextGrad Upstream Attribution & Grounded KV/Decode Economics (`Current v2.1.5`)**: Authored `docs/PROMPT_OPTIMIZATION_RESEARCH_PACK.md` (`68L`) and decomposed Engine 4 across clean `<= 343L` modules: `ingestion/prompt_polyglot.py` (`318L`), unified 7-dialect `shared.py` (`326L`), ADK `instruction=` + CrewAI factory-enriched `python_parser.py` (`343L`), apostrophe-safe `ts_parser.py` (`138L`), expanded `prompt_scanner.py` (`241L`) & `generic_traces.py` (`287L`), `optimizers/prompt_invariants.py` (`343L`), `prompt_signals.py` (`312L`), `prompt_economics.py` (`223L`), `prompt_eval.py` (`266L`), `prompt_mutations.py` (`200L`), `prompt_gepa.py` (`291L`), `prompt_opt.py` (`286L`), coupled `orchestrator.py` (`339L`), `codemods/prompt_file_patcher.py` (`199L`), `python_codemod.py` (`337L`), `ts_codemod.py` (`140L`), `mcp/context_probes.py` (`227L`), `directive_builder.py` (`337L` with 14 added Engine 4 `FORBIDDEN_IP_TERMS`), and `loop_engine.py` (`330L`). Eliminates 1D length-conflated Pareto scores, arbitrary `tok_pct * 0.4` latency scaling, `max_tokens=1024` truncation, exact-word synonym traps, JSON-only failure mining, and downstream blame blindness while guarding CCoT quantitative small models, WAL-caching reflections (`awo_prompt_reflection_cache`), supporting ASGI async loops, and patching external YAML/JSON/TOML/MD/Jinja files. Verified across `tests_awo` (**86/86 passed** incl. `8/8` 11-archetype tests in `test_prompt_optimization_engine.py` + live `invoice_processing` benchmark check), Frontend (`tsc --noEmit`, **4/4 Vitest suites / 10 tests**, `vite build`), all **111 `awo/` `.py` files** (`max 347L <= 350L`, `0` legacy imports, `0` Engine 4 unused imports), and protected baseline SHA-256 unchanged.
