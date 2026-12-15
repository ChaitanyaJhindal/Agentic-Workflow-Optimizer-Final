# AWO (Agentic Workflow Optimizer) v2.1 — SYSTEM BRAIN & SINGLE SOURCE OF TRUTH

> **LAST UPDATED**: 2026-12-16
> **VERSION**: `2.1.3` (Sprint 2 Optimizer Upgrades: vCache + Trace-GEPA + AgentPrune + Nested JSONPath + `W*` Window + Clopper-Pearson/Clustered Gate)
> **VERIFIED STATUS**: `tests_awo`: **65 passed** | `Target-MAS-Dataset-main/tests`: **229 passed** (`-m "not smoke"`) | Frontend (`tsc --noEmit`, `vitest`, `vite build`): **5 test files / 14 tests passed** | `awo/`: **100 `.py` files, max 347L (`<= 350L`)**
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
  - [4.1 Universal Ingestion, Framework Compatibility Matrix & Trace Synthesis](#41-universal-ingestion-framework-compatibility-matrix--trace-synthesis)
  - [4.2 Token-Minimal Indexing, Budget Packing & Sandboxed Data Analyst](#42-token-minimal-indexing-budget-packing--sandboxed-data-analyst)
  - [4.3 The 7 Optimization Engines (How Every Parameter Is Optimized)](#43-the-7-optimization-engines-how-every-parameter-is-optimized)
  - [4.4 Cross-Engine Conflict Resolution & Pareto Frontier](#44-cross-engine-conflict-resolution--pareto-frontier)
  - [4.5 Lossless AST Codemods (How Code Edits Happen Safely)](#45-lossless-ast-codemods-how-code-edits-happen-safely)
  - [4.6 4-Tier Behavioral Equivalence Gate & Paired Bootstrap 95% CI](#46-4-tier-behavioral-equivalence-gate--paired-bootstrap-95-ci)
  - [4.7 Runtime Proxy, Two-Tier Semantic Cache, Pools & SHA-256 Ledger](#47-runtime-proxy-two-tier-semantic-cache-pools--sha-256-ledger)
  - [4.8 Dynamic Scaling & Honest Practical Limits](#48-dynamic-scaling--honest-practical-limits)
  - [4.9 Target-MAS 5-Dimension Discovery (`Target-MAS-Dataset-main/optimization_agent/`)](#49-target-mas-5-dimension-discovery-target-mas-dataset-mainoptimization_agent)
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
   |  -> TraceIndex (SQLite WAL 5 tables) + HybridSearchIndex (Symbol+TFIDF|
   |  -> TraceAnalyst (6 zero-token recipes + AST-whitelisted Pandas QA)   |
   |  -> budget_packer (diff-only JSON, statistical profiles, deduped sys) |
   +-----------------------------------+-----------------------------------+
                                       |
                                       v
   +-----------------------------------------------------------------------+
   |         7-ENGINE PARETO OPTIMIZER, CODEMODS & EQUIVALENCE GATE        |
   |  1. Caching (prefix + semantic cluster)  5. Topology (DP + rule->code)|
   |  2. Model Routing (Arch-5 Live Catalog    6. Handoff (JSONPath + Store)|
   |     + 0-Flip Tournament + Hysteresis)     7. Deep Context-Bloat (6-lens|
   |  4. Prompt Opt (GEPA-lite)                  fixed-point + JEV/Gemini) |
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
| **ADR-03** | **Token-Minimal Indexing & Sandboxed Python Analyst (`TraceAnalyst`) vs. Raw Trace Dumps** | Raw traces, nested handoff payloads, and unindexed repos explode input token costs. Instead, ingestion writes normalized SQLite tables (`TraceIndex`) + TF-IDF search (`HybridSearchIndex`); `TraceAnalyst` computes 6 deterministic zero-token recipes and AST-whitelisted Pandas code; `budget_packer` sends only field statistics, deduplicated shared prompt clauses, and key-level diffs. | Truncating raw JSON blindly loses rare failure tails and wastes 70–95% of judge tokens on unchanged boilerplate fields. |
| **ADR-04** | **Structure-Free "Drop Anything" Ingestion** | Real enterprise repos lack `workflow.json` or TraceProfiler folders. `AWOOptimizer` accepts arbitrary dirs, single scripts, `.zip` archives, `.ipynb` notebooks, `.ts/.js/.jsx/.cjs`, `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`, `.yaml/.toml/.md/.prompt/.jinja`, or trace-only CSV/JSONL/OTel/arbitrary JSON files (`synthesize_graph_from_traces`). | Requiring curated repo layouts fails on real customer drops and blocks instant demos. |
| **ADR-05** | **3-Option Visual Distribution Architecture** | Supports every customer trust boundary: **Option 1** (Drop UI / Multipart Upload + Data Analyst), **Option 2** (BYO AI Coding Agent via `SKILL.md` + `awo mcp` so proprietary code never leaves their machine), **Option 3** (1-line Proxy `OPENAI_BASE_URL` + GitHub PR Bot). | Upload-only SaaS fails enterprise security reviews where source code cannot leave customer networks. |
| **ADR-06** | **Cross-Process SQLite WAL `ActivityLog` + `/ws/enterprise`** | `awo mcp` runs over stdio in a separate IDE subprocess, CLI runs in terminals, and UI uploads hit FastAPI. Writing telemetry into WAL-mode SQLite (`awo_activity_events`) lets FastAPI tail `since_id` every `0.35s` and stream all sources live to `EnterprisePage.tsx` with `explicit_project_root` isolating unit-test runs into `tmp_path`. | In-memory Python `EventBus` queues cannot observe external `awo mcp` or CLI subprocess runs. |
| **ADR-07** | **Lossless LibCST / TS AST Codemods** | `python_codemod.py` rewrites call kwargs (`leave_Call`), raw HTTP JSON dict `"model"` keys (`leave_DictElement`), proxy `base_url` injection, and prompt literals (`leave_SimpleString`) while preserving every comment, docstring, and blank line, validating syntax via `ast.parse` and handling single-file drops. | LLM full-file rewrites risk subtle syntax damage, dropped comments, and hidden logic regressions. |
| **ADR-08** | **4-Tier Behavioral Equivalence Gate** | Cost savings without accuracy parity destroys trust. `VerificationGate` mandates Tier-0 valid JSON/schema (`>= 1.0`), Tier-1 canonical decision leaf parity (`0` decision flips allowed!), Tier-2 TF-IDF cosine (`>= 0.75`), optional swap-consistent Tier-3 diff judge (`>= 0.75`), and paired bootstrap 95% CIs before approving rollouts. | Embedding cosine alone misses single-token semantic flips (`APPROVE` -> `REJECT`). |
| **ADR-09** | **SHA-256 Hash-Chained `SavingsLedger`** | Every cached response, routed model, or pruned handoff appends an entry linking `prev_hash` -> `entry_hash` (`SHA-256`), enabling tamper-evident ROI verification and automated 20% gain-share invoicing. | Plain integer counters cannot withstand enterprise finance or procurement audits. |
| **ADR-10** | **Strict `<= 350`-Line Module Cap & Lazy Cross-Module Imports** | Keeps every file under `awo/` focused and maintainable (`max = 346L`). Moves shared helpers (`_try_parse_json`, `_flatten_canonical` inside `budget_packer.py` functions; `GroqConsolidationClient` inside `llm_client.py` factories) lazily to guarantee zero import cycles. | Monolithic files (`> 1000L`) and top-level cross-package cycles stall development and break isolated imports. |
| **ADR-11** | **Dynamic Zero-Hardcode 2D Pixel Office (`SessionStore` + `/api/v2/sessions*`)** | Frontend `Office` & Workplace tabs read exclusively from `/api/v2/sessions*` and auto-sync over `WS /ws/enterprise` whenever Drop UI, MCP tools (`awo_scan_repo`, `awo_optimize_anything`, `awo_verify_equivalence`), Live Proxy, or PR Linter analyze a codebase, with a 3-option empty state when none exist. Legacy `/api/workflows/*` routes remain untouched for backend tests. | Loading fixed `Target-MAS-Dataset-main/Agents/*` fixtures in the UI broke multi-tenant onboarding and masked live customer uploads/MCP/proxy streams. |
| **ADR-12** | **Stateful Black-Box MCP Instructor <-> Sandboxed Coding Agent Executor Loop** | Shifts repo/trace ingestion, local sandbox edits, and baseline-vs-sandbox execution onto the user's coding agent over MCP (`awo_begin_optimization`, `awo_submit_observation`, `awo_get_session_status`, `awo_abort_session`) using rotated `step_token`s in SQLite WAL (`awo_loop_sessions`). Keeps all 7 optimizer formulas, Pareto weights, and 4-Tier thresholds hidden server-side (`FORBIDDEN_IP_TERMS` guard) while mandating `main_repo_untouched == True` during optimization waves. Legacy upload tools are opt-in via `AWO_ENABLE_LEGACY_MCP_TOOLS=1`. | Reduces MCP server ingestion overhead and prevents proprietary algorithm leakage vs. one-shot uploader tools or server-initiated A2A/deprecated MCP sampling. |
| **ADR-13** | **Engine 7 Deterministic-First + KV Break-Even + Fixed-Point Convergence (`CausalPinLedger`)** | Splits deep context-bloat forensics into Layer A (0-token AST + byte LCP + 6-bucket utilization + cycle math), Layer B (hybrid Gemini/JEV strictly on `<= 2,400`-char compressed cards), KV-Cache break-even math (`tokens_stripped > invalidated_prefix * 0.75`), error-preserving deterministic observation masking (JetBrains *"The Complexity Trap"*), bounded 3-pass virtual projection (`idempotent_remaining_findings == 0`), and counterfactual Layer C auto-revert pinning. | Avoids LLM-dumping raw traces, prevents naive mid-prefix pruning from raising cached input bills, and stops blind error stripping that causes infinite retry loops. |
| **ADR-14** | **Hybrid GCP `GeminiProvider` + Single-Container Cloud Run Deployment** | Combines Google Gemini API credits (`GEMINI_API_KEY`/`GOOGLE_API_KEY`) with OpenRouter TypeSafe JEV (`typesafe/jev-1.14`) and serves both the Vite-built React Pixel Office SPA and FastAPI/MCP backend in one multi-stage container (`Dockerfile`, `$PORT=8080`, `AWO_FRONTEND_DIST_DIR`). | Avoids 2-service CORS/proxy complexity on Render/Cloud Run while letting optimization intelligence scale on GCP trial credits alongside Groq-isolated benchmark agents. |
| **ADR-15** | **Engine 2 Arch-5 Dual-Mode Universal Model Routing, Shadow Tournament & Hysteresis Pinning** | Replaces hardcoded catalogs/heuristics with live OpenRouter `/api/v1/models` + targeted `/endpoints` telemetry cached in SQLite (`24h` TTL) with `100ms`/`10 TPS` quantization (`catalog_hash`), hard capability/expiration filters (`14d` buffer), Pareto Top-`K=5` shortlist + optional JEV task-need classification, `N=15` stratified trace shadow tournament (`<= $0.15/node`, `0` decision flips, `p90 <= 1.15x`), closed-form 1-hop cascade (Dekoninck et al., ICML 2025), content-addressed WAL SQLite `awo_routing_pins` (`15%` hysteresis switch margin + `CI95_low > 0` vs. immediate deprecation/regression eviction), coupled Engine 7 -> Engine 2 orchestrator ordering, and `<5ms` `runtime_router.py` proxy cascade/failover. | Adds controlled SQLite state and tournament sample cap vs. zero-state regex routing, eliminating noisy latency churn, Prediction-Decision Mismatch, and double-counting with Engine 7 context stripping. |
| **ADR-16** | **Sprint 2 Research-Backed Engine 1/4/5/6/7 & Statistical Gate Upgrades** | Upgrades Engine 1 with causal entity-locked **vCache threshold sweeping** + Clopper-Pearson `<=5%` upper error certification (dropping safely to `exact_only` on decision flips); Engine 4 with **trace-guided GEPA** Pareto prompt evolution (`feedback_card`, schema compaction, failure guards, crossover); Engine 5 with **AgentPrune** spatial shortcut/zero-info edge pruning & converged temporal round capping; Engine 6 with recursive **nested JSONPath** dict/`[*]` projection; Engine 7 with **empirical lookback window $W^*$** (`>=95%` recall curve); and `VerificationGate` with pure-stdlib **Clopper-Pearson bounds** and **session-clustered paired bootstrap** (`scipy`-free). | Adds deterministic static/trace checks ahead of selective reflection and tightens statistical verification for small/clustered workloads without heavy dependencies. |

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
| `Ingestion_Traces_final/Ingestion_Traces/` | Dir | Recorded runtime execution traces across all 11 workflows (`contract_review`, `customer_support`, `expense_reimbursement`, `incident_triage`, `inventory_replenishment`, `invoice_processing`, `market_research`, `order_fulfillment_synthetic`, `procurement_supplier_selection`, `recruitment_screening`, `sales_lead_qualification`). |

### 3.2 Core Platform Package (`awo/` — 100 Python Files, All `<= 347` Lines)

#### Entrypoints, Configuration, IR & Engine
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/__init__.py` | 32L | Public SDK facade (`__version__ = "2.1.0"`): exports `AWOSettings`, `AWOOptimizer`, `optimize_anything`, `create_provider`, `create_target_agent_provider`, `AsyncDAGEngine`. |
| `awo/config.py` | 258L | `AWOSettings`, `mask_secret`, `scrub_secrets`, `discover_groq_key_entries`, `run_coro_safely`; Pydantic settings loading `.env`, honoring `AWO_SKIP_DOTENV=1`, Groq/Gemini/OpenRouter/JEV + `AWO_ROUTING_*` config. |
| `awo/drop_in.py` | 321L | `AWOOptimizer`, `optimize_anything`, `_extract_zip_safely`, `_looks_like_trace_json`; universal orchestrator running 6 visual pipeline stages + Engine 7 `context_audit` + Engine 2 `routing_audit` + `parallel_diagnostics` + `PRLinter` + `ActivityLog` + `SessionStore` sync. |
| `awo/cli.py` | 175L | `main`; 8 CLI subcommands: `scan`, `analyze`, `optimize`, `drop`, `query`, `proxy`, `savings`, `mcp`. |
| `awo/ir/__init__.py` | 47L | Exports canonical IR Pydantic models including Engine 3 parallel diagnostics models. |
| `awo/ir/models.py` | 232L | `ModelConfig`, `PromptTemplate`, `ToolSpec`, `AgentNode` (`purity_status`, `write_fields`, `state_reducers`), `DataEdge` (`observed_execution_order`), `WorkflowGraph`, `SpanRecord`, `ExecutionTrace`, `NodeTelemetryStats`, `WorkflowStats`, `OptimizationCandidate`, `OptimizationPlan` (`parallel_diagnostics`, `routing_audit`), `VerificationReport` (incl. `tier0_pass_ci95_low`, `decision_flip_rate_ci95_high`, `clustered_bootstrap_used`, `cluster_count`). |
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
| `awo/ingestion/python_parser.py` | 345L | `scan_python_file`; Python AST extractor scanning top-level functions & class methods (`ClassDef`) for CrewAI, LangGraph, PydanticAI, OpenAI, Anthropic, Groq, Google SDK, and `requests`/`httpx` calls, tool purity, and prompt slots. |
| `awo/ingestion/ts_parser.py` | 138L | `scan_ts_file`; call-bounded extractor for TypeScript/JavaScript AI SDK (`ai`, `@ai-sdk/*`, `openai`, `anthropic`, `fetch`/`axios` stripping LLM `fetch` own POST header before mutating checks) and TS purity tagging (`known_impure` / `unknown_opaque`). |
| `awo/ingestion/prompt_scanner.py` | 226L | `scan_prompt_file`, `_scan_generic_code_file`; parses `.yaml/.yml`, `.json`, `.toml`, `.md/.txt/.prompt/.jinja/.j2`, plus polyglot HTTP/model calls in `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`. |
| `awo/ingestion/shared.py` | 337L | `SKIP_DIRS`, `is_validation_name`, `build_prompt_template`, `ALL_IMPURE_HINTS`, `classify_purity_tri_state` (word-token boundary matcher preventing `postprocess`/`book_info` false-positive impurities), AST/tool purity helpers shared across parsers. |
| `awo/ingestion/runtime_collector.py` | 332L | `ingest_traces`; normalizes OTel `resourceSpans`, AWO Proxy spans, single/multi Target-MAS legacy JSON traces, nanosecond intervals, and Engine 7 message/session/turn/branch fields into `ExecutionTrace`. |
| `awo/ingestion/generic_traces.py` | 287L | `import_generic_traces`, `synthesize_graph_from_traces`; flexible alias mapping for arbitrary CSV/JSONL/NDJSON trace files preserving intervals, structured messages, and emitting `observed_execution_order` fallback edges. |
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
| `awo/optimizers/__init__.py` | 42L | Exports all 7 optimization analyzers (`calibrate_vcache_threshold`, `run_gepa_evolution`, `analyze_agent_prune`, `project_payload_by_jsonpaths`, `compute_optimal_history_window`, Engine 2/3 helpers incl.) + orchestrator helpers. |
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
| `awo/optimizers/prompt_gepa.py` | 280L | `PromptVariant`, `extract_trace_reflection_signals`, `mutate_schema_compact`, `mutate_failure_guard`, `crossover_pareto_variants`, `run_gepa_evolution`; trace-guided Pareto prompt evolution across bounded generations with seed deduplication. |
| `awo/optimizers/prompt_opt.py` | 247L | `count_tokens`, `compress_prompt_preserving_invariants`, `analyze_prompt_optimization`, `build_openrouter_reflect_fn`; `tiktoken` compression + trace-guided GEPA Pareto evolution preserving fenced/indented blocks, slots, and case-insensitive constraints. |
| `awo/optimizers/agent_prune.py` | 235L | `analyze_agent_prune`; AgentPrune one-shot spatial redundant edge pruning (`topo_edge_prune_*`, transitive shortcuts & `<3%` zero-info broadcasts) and converged temporal round capping (`topo_round_cap_*`, cosine `>=0.96`, `0` flips). |
| `awo/optimizers/topology.py` | 238L | `analyze_topology`; safer rule-to-code compilation (`not is_validation_gate`, `len(tools)==0`, `call_count>=15`), pass-through pruning, DP adjacent-chain consolidation, and `analyze_agent_prune` spatio-temporal pruning. |
| `awo/optimizers/handoff_jsonpath.py` | 179L | `extract_jsonpath_weights`, `infer_consumed_jsonpaths`, `project_payload_by_jsonpaths`, `find_nested_prunable_paths`; recursive nested dict/`[*]` JSONPath def-use extraction & runtime projector. |
| `awo/optimizers/handoff.py` | 266L | `ArtifactStore`, `analyze_data_handoffs`; top-level & recursive nested JSONPath def-use projection (`handoff_nested_*`, protecting `final_output`) + active-consumer-validated artifact offload (`requires_shadow_validation=True`). |
| `awo/optimizers/context_lenses_a.py` | 304L | `infer_topology_fingerprint`, `evaluate_cache_vs_prune`, `lcp_prefix_audit`, `dead_context_audit`; Layer A Lens 1 (byte-0 LCP & canonical JSON serialization check) + Lens 2 (`<2%` utilization) + KV break-even guard. |
| `awo/optimizers/context_window.py` | 110L | `compute_optimal_history_window`; empirical lookback lag recall curve calibrating smallest window `W*` achieving `>=95%` lookback recall (`default=2`, tight `W=1` on independent >=3-turn histories). |
| `awo/optimizers/context_lenses_b.py` | 334L | `turn_decay_audit`, `retry_blast_radius`, `branch_variance_audit`, `extract_guard_and_rule_pairs`; Layer A Lenses 3–6 (data-driven `W*` lookback window, growth slope, noise ratio, dead compactor, cross-turn leakage, cycle blast radius, idempotent retries, blind validator, branch matrix, code-vs-prompt rules). |
| `awo/optimizers/context_reasoner.py` | 278L | `deduplicate_code_vs_prompt_rules`, `verify_dead_context_blocks`, `synthesize_architectural_remediations`; Layer B selective hybrid (`GeminiProvider`/OpenRouter + `typesafe/jev-1.14`) over `<= 2,400`-char compressed cards with offline safety policy protection. |
| `awo/optimizers/context_candidates.py` | 300L | `project_virtual_fixes`, `build_candidates_and_roadmap`, `verify_context_candidates_counterfactually`; virtual fixed-point IR projection & Layer C counterfactual 4-Tier auto-revert + Causal Pin Ledger. |
| `awo/optimizers/context_bloat.py` | 212L | `DeepContextBloatEngine`, `analyze_context_bloat`; bounded 3-pass fixed-point Engine 7 coordinator + mathematical idempotence check (`remaining_findings == 0`). |
| `awo/optimizers/orchestrator.py` | 292L | `detect_plan_conflicts`, `select_pareto_candidates`, `OptimizationOrchestrator` (`build_plan`, `build_plan_async`); runs Engine 7 before Engine 2 (`effective_prompt_tokens` coupling), passes `traces` into GEPA & AgentPrune, links edge-prune/artifact/nested conflicts, caps per-node savings at baseline, and computes Non-Dominated Pareto Frontier. |
| `awo/codemods/__init__.py` | 11L | Exports Python & TS codemod functions. |
| `awo/codemods/python_codemod.py` | 284L | `CodemodResult`, `build_unified_diff`, `apply_python_codemods`, `apply_codemods_to_repo`; LibCST lossless AST transformer (`leave_Call`, `leave_DictElement`, `leave_SimpleString`, single-file/`source_files` support, safe skip for advisory parallel specs). |
| `awo/codemods/ts_codemod.py` | 120L | `apply_ts_codemods`; comment-preserving JS/TS model swap, Vercel/OpenAI SDK `baseURL` injection, and prompt diff emission. |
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
| `awo/mcp/context_probes.py` | 218L | `CONTEXT_FORENSIC_PROBE_SNIPPET`, `translate_context_candidate_to_directive`, `hydrate_context_forensics`; zero-raw-trace local probe (ISO/epoch timestamps, per-pair `pair_overlaps`, `telemetry_overlap_ratio` & gate pass rates) & neutral MCP directive translator. |
| `awo/mcp/parallel_directives.py` | 120L | `translate_parallel_candidate_to_directive`; IP-safe opaque directive translator across wave (`pair_overlaps`), intra-node loop/IO/offload/pool, and speculative read-only subtypes. |
| `awo/mcp/routing_probes.py` | 82L | `ROUTING_SANDBOX_EVAL_SNIPPET`, `translate_routing_candidate_to_directive`, `confirm_verified_routing_pins`; IP-safe MCP sandbox challenger evaluator & verified routing pin persistence. |
| `awo/mcp/ir_assembler.py` | 314L | `assemble_workflow_graph`, `assemble_workflow_stats_and_traces`, `identify_targeted_fetch_nodes`; server-side IR construction + forensic/purity hydration. |
| `awo/mcp/directive_builder.py` | 309L | `FORBIDDEN_IP_TERMS`, `translate_candidate_to_directive`, `format_verification_rejection`, `build_*_directive`; opaque action directives with expanded Engine 2, 3, 7, & Sprint 2 anti-leak guard plus spatial-edge/round-cap/nested-filter actions. |
| `awo/mcp/loop_verifier.py` | 266L | `usable_api_key`, `resolve_optimizer_provider`, `create_loop_provider`, `evaluate_wave_samples`, `record_verified_wave`, `build_*_directive`; safe 4-Tier verification, routing pin confirmation, & `SavingsLedger` / `SessionStore` persistence. |
| `awo/mcp/loop_engine.py` | 330L | `InstructorLoopEngine`; stateful closed-loop coordinator handling conditional Phase 2b deep-dives, sandbox guards, Engine 7 context audit persistence, wave execution (routing challengers, Pareto-only speculative filter), remediation caps, and live UI sync. |
| `awo/mcp/loop_tools.py` | 200L | `tool_awo_begin_optimization`, `tool_awo_submit_observation`, `tool_awo_get_session_status`, `tool_awo_abort_session`, `register_instructor_loop_tools`, native MCP prompt (`awo-optimize-workflow`), and readable `CallToolResult` error surfacing. |
| `awo/mcp/http_transport.py` | 129L | `handle_mcp_jsonrpc`, `mcp_endpoint_info`; Streamable HTTP JSON-RPC 2.0 adapter supporting `tools/*`, `prompts/list`, `prompts/get`, and `structuredContent`. |
| `awo/mcp/server.py` | 347L | `create_awo_mcp_server` (`MCPServer`); mounts Instructor Loop tools + `awo_get_savings_report` by default, gating legacy uploader tools behind `AWO_ENABLE_LEGACY_MCP_TOOLS=1`. |
| `awo/integrations/__init__.py` | 1L | Integration namespace marker. |
| `awo/integrations/github_app/__init__.py` | 6L | Exports `PRLinter`, `PRLintReport`, `PRCreator`, `PRPatchBundle`. |
| `awo/integrations/github_app/pr_linter.py` | 96L | `PRLinter`, `PRLintReport`; scans repos/snippets and formats Markdown PR audit tables (rendering negative-USD speculative trade-offs cleanly) plus graph/stats capture. |
| `awo/integrations/github_app/pr_creator.py` | 102L | `PRCreator`, `PRPatchBundle`; validates patches inside `IsolatedCodeSandbox` and optionally opens GitHub PRs via REST API. |

### 3.3 `awo` Test Suite (`tests_awo/` — 14 Files, 65 Tests)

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
| **Google ADK (`google.adk.agents`)** | Detects `google` imports and `*Agent(...)` / `LlmAgent(...)` calls, `name=`, `model=`, `tools=[...]`, and tool purity; model swaps work via LibCST. | Partial static plan (model routing + basic node stats + Engine 7 trace forensics); **2 current gaps** if no traces supplied: (1) ADK singular `instruction=` / `output_key=` kwargs aren't extracted into `PromptTemplate`/`output_fields` yet (parser reads `instructions`/`system_prompt`/`goal`), and (2) `SequentialAgent` / `ParallelAgent` / `LoopAgent` `sub_agents=[...]` orchestration edges aren't auto-wired from static AST yet. | **Partial static (full when paired with OTel/JSONL traces or MCP).** |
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

### 4.3 The 7 Optimization Engines (How Every Parameter Is Optimized)

#### Engine 1 — Caching & KV Prefix Alignment (`awo/optimizers/caching.py`)
1. **Prefix KV Stability:** Checks the first `300` chars of `system_prompt` (length `>= 120`) for volatile template variables (`timestamp`, `current_time`, `now`, `date`, `today`, `request_id`, `trace_id`, `uuid`, `run_id`) or `prefix_cacheable_ratio < 0.45`. *Why:* Even one changing date at the start of a system prompt destroys provider KV prefix reuse on every single call. *Decision:* Reorder volatile fields to the end (and add OpenRouter `cache_control`), lifting static prefix share to `0.70` and pricing exact cached-token savings (`latency_reduction = gain_ratio * 22%`).
   - *On `acme_invoice_pipeline`:* Flags `intake_parser`'s `"Today is {current_date}..."` prefix.
2. **Adaptive vCache Threshold Sweep (`calibrate_vcache_threshold`):** For nodes with `>= 4` trace prompts (preferring dynamic user messages), sweeps $\tau \in \{0.80, 0.84, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99\}$ causally ($j < i$) under identical `_entity_signature` locks. When outputs exist, checks `compute_tier1_equivalence` (`decision_flips == 0`, `score >= 0.80`) and `compute_tier2_cosine >= 0.75`, certifies the lowest zero-false-hit $\tau^*$ with Clopper-Pearson upper error bound `<= 0.05` (`vcache_certified=True`), or drops cleanly to **exact-only caching** (`tau=1.0`, `cache_mode="exact_only"`) if every semantic threshold incurs a false hit.

#### Engine 2 — Arch-5 Universal, Research-Backed, Deterministic Model Routing & Cascade (`awo/providers/openrouter_catalog.py`, `awo/optimizers/routing_{models,shortlist,tournament,ledger}.py`, `awo/optimizers/model_routing.py`)
Replaces hardcoded model catalogs and heuristic guessing with **Dual-Mode Hybrid Routing (Arch 5)**:
1. **Live Catalog Sync & Quantization (`openrouter_catalog.py`):** Fetches `GET /api/v1/models` and targeted `GET /api/v1/models/{author}/{slug}/endpoints` (`<= 15` evenly spread models when live telemetry requested), quantizes noisy telemetry (`100ms` latency buckets, `10 TPS` throughput buckets, floored integer uptime `%`, `4`-decimal USD/1k) before computing canonical `catalog_hash`, and persists in SQLite WAL `awo_model_catalog_cache` (`TTL = 86400s`, offline/legacy adapters supported).
2. **DAG Profiling, Optional JEV & Hard Filter (`routing_shortlist.py`):** Combines `score_deterministic_complexity`, Tarjan SCC cyclic membership, `is_validation_gate`, effective post-Engine-7 prompt tokens, and cached (`node_fingerprint_hash`) optional `typesafe/jev-1.14` classification. Excludes `pricing < 0` meta-routers (`openrouter/auto`), deprecated/expiring models (`expiration_date <= now + 14d`), insufficient `context_length` (`< 1.25 * max(raw_p, eff_p) + c_req`), missing `tools` / `response_format` / `reasoning` / modalities, missing `ZDR` (when required), `status == "down"`, and `uptime < 95%`.
3. **Top-`K=5` Pareto Shortlist + Stratified Shadow Tournament + 1-Hop Cascade (`routing_shortlist.py`, `routing_tournament.py`):** Picks 2D non-dominated layers over `(cost_1k_q, p50_ms_q)` (`cheapest_viable`, `budget_balanced`, `mid_tier`, `speed_leader`, `baseline`) and evaluates `N = 15` deterministic stratified samples (`<= \$0.15/node` cap) through `VerificationGate(..., max_decision_flips=0)` and `p90 <= 1.15x` baseline ceiling. Under default `cost_first` (`:floor`, overridable to `balanced_pareto` or `latency_first`/`:nitro`), evaluates closed-form **1-hop cascade** (*Dekoninck et al., ICML 2025*) to the cheapest 0-flip verified model whenever a cheaper candidate fails `0 < e <= 0.35` samples cleanly escalated with `0` net flips.
4. **Content-Addressed Hysteresis Pinning (`routing_ledger.py`):** Keys WAL `awo_routing_pins` by `(workflow_hash, node_id, policy_hash)`. Holds the pinned model $M_{\text{pin}}$ against minor price fluctuations unless (a) forced eviction fires (`missing`, `<= 14d` deprecation, broken constraint/latency ceiling, or `> 0` flips) or (b) a verified challenger passes with `0` flips, `>= 15%` savings vs. $M_{\text{pin}}$, and `CI95_low > 0`.
   - *On `acme_invoice_pipeline`:* Runs Engine 7 context strip first -> evaluates post-bloat effective tokens on `intake_parser` against live OpenRouter Pareto shortlist -> pins winning slug/cascade in SQLite + emits `:floor`/`fallback_chain` LibCST swap while keeping `compliance_approver` untouched or gated by `0` flips.

#### Engine 3 — Universal Arch 6 Parallelization & Concurrency Engine (`awo/optimizers/parallelization.py`, `parallel_graph.py`, `parallel_cpm.py`, `parallel_intra.py`, `parallel_speculative.py`)
1. **Layer 1 — Cycle-Safe Graph & Scoped Bernstein Compiler (`parallel_graph.py`):** Runs Tarjan SCC (`compute_tarjan_sccs`) to peel retry back-edges without silently dropping cyclic nodes; relaxes unconditional (`conditional=False`) `control_flow` edges when both endpoints have inspected I/O and zero Bernstein/effect interference (`build_relaxed_dependency_dag`) while contract-propagating downstream joins and observed execution predecessors. Enforces scoped Bernstein RAW/WAR/WAW non-interference (only treating `output_fields` as shared-state writes when `framework=="langgraph"`, explicit `write_fields`, or AST shared-state mutations exist, and exempting keys with `Annotated[..., reducer]`) alongside 3-state purity (`verified_pure`, `known_impure`, `unknown_opaque` across Python/TS/trace-only/MCP).
2. **Layer 1b — Intra-Node Forensics (`intra_node_forensics.py`, `parallel_intra.py`):** Detects `sequential_for_loop`, `adjacent_independent_io`, `background_offload` (post-response audit/logging), and `nested_pool_explosion` inside single-agent orchestrators, capping async fan-out cleanly at bounded `max_concurrency=5` (`Semaphore` ceiling `8`).
3. **Layer 2 — Empirical Timestamp Overlap, Exact CPM Delta, Speculative Overlap & KV/Rate-Limit Guard (`parallel_cpm.py`, `parallel_speculative.py`):** Suppresses waves already running concurrently in OTel/Proxy/generic span intervals (`overlap_ratio >= 0.50`); scores true Critical Path Method (`baseline_cpm - projected_cpm`) where baseline `E_base` retains relaxed `control_flow` edges; evaluates lossless read-only speculative overlap (`verified_pure` target, `p_hit >= 0.75`, `N >= 5`, `>= 5.0%` CPM gain) as negative-USD cost–latency trade-offs; escalates `risk_level="medium"` when `fan_out >= 5` on `>= 1024`-token static prefixes.
4. **Layer 3 — Bounded JEV / LLM Ambiguity Resolver & 4-Tier Gate (`parallel_speculative.py`, `parallelization.py`):** Optionally sends `<= 2,400`-char cards via `GeminiProvider`/`OpenRouterProvider` (`call_jev`) with full offline fallback and ASGI event-loop safety (`analyze_parallelization_async` / `run_coro_safely`), never letting Layer 3 stamp `verified_pure` or clear `requires_shadow_validation=True`.
   - *On `acme_invoice_pipeline`:* `po_matcher` (`1200 ms`) and `tax_validator` (`1100 ms`) parallelize via bounded `asyncio.gather`, saving `1100 ms` (`1.92x` branch speedup).

#### Engine 4 — Trace-Guided GEPA Pareto Prompt Evolution (`awo/optimizers/prompt_opt.py`, `awo/optimizers/prompt_gepa.py`)
1. Measures baseline system prompt using `tiktoken` (`cl100k_base`); skips prompts `< 24` tokens.
2. **Trace Failure Mining (`extract_trace_reflection_signals`):** Extracts zero-LLM-token runtime error counts, retries, JSON parse failures, and completion spikes into a compact `<= 1,400`-char `feedback_card`.
3. **Invariant-Preserving GEPA Loop (`run_gepa_evolution`):** Snapshots `{placeholder}` slots, case-insensitive constraints (`MUST`, `NEVER`, `ONLY`, `STRICT`, `JSON`, `REQUIRED`), `output_fields`, fenced code blocks, and JSON indentation; evolves Gen-0 `compress_prompt_preserving_invariants`, deterministic `mutate_schema_compact` / `mutate_failure_guard`, optional 3-arg trace-guided LLM reflection (`build_openrouter_reflect_fn`, deduplicated per unique seed), and `crossover_pareto_variants` across a 2D `(eval_score, tokens)` Pareto frontier (`max_generations=3`). Emits candidate when `saved_tokens >= 4` or proven quality lift `>= 0.08`.
   - *On `acme_invoice_pipeline`:* Compresses `"Please ensure that you carefully extract valid JSON..."` on `intake_parser` while guaranteeing `{current_date}`, `JSON`, `vendor`, `amount`, `currency` stay intact.

#### Engine 5 — Topology Optimization: Compilation, Pruning, AgentPrune & DP Chain Merge (`awo/optimizers/topology.py`, `awo/optimizers/agent_prune.py`)
1. **Deterministic Rule-to-Code Compilation (`topo_rule_<node>`):** Triggers if non-validator, 0-tool node matches strict rule keywords **OR** telemetry has `call_count >= 15`, `output_determinism_score >= 0.90`, and `completion_tokens <= 80`. Replaces the LLM call with plain Python (`100%` token/cost reduction, `90%` latency drop).
   - *On `acme_invoice_pipeline`:* Compiles `amount_threshold_check` directly into Python.
2. **Pass-Through Pruning (`topo_prune_<node>`):** Eliminates trivial wrapper steps (`format only`, `pass through`, `reformat`, `wrap in json`, `echo`) when `prompt_tokens <= 200` and `completion_tokens <= 120`.
3. **DP Adjacent-Chain Consolidation (`topo_consolidate_*`):** Finds strictly linear unconditional `data_flow` sub-chains (`out_degree == 1` -> `in_degree == 1`), splits out **and protects** all `is_validation_gate`, non-`verified_pure`, tool-using, and already-targeted nodes, then runs DP over merge windows of size 2–3 bounded by `sum(tokens) <= 0.65 * model.context_window` and cross-model cost profitability. (Strict guardrail: `compliance_approver` is never merged.)
4. **AgentPrune Spatio-Temporal Pruning (`agent_prune.py`):** Prunes redundant non-conditional spatial edges (`topo_edge_prune_*`) from non-validators into multi-input joins when alternate multi-hop paths cover `fields_consumed` or `>= 4` co-occurring traces transfer `< 3%` structural identifiers (`zero_info_broadcast`), and caps converged multi-round loops (`topo_round_cap_*`) where consecutive rounds hit cosine `>= 0.96` with `0` flips.

#### Engine 6 — Transitive & Nested JSONPath Handoff Pruning & ArtifactStore (`awo/optimizers/handoff.py`, `awo/optimizers/handoff_jsonpath.py`)
1. **Top-Level & Nested Recursive JSONPath Def-Use Projection (`handoff_proj_*`, `handoff_nested_*`):** Walks reachable downstream consumers plus `tr.final_output` to prune unreferenced top-level keys AND unreferenced nested dot/`[*]` array paths inside retained structs (`$.invoice.raw_pdf_pages`, `$.invoice.items[*].debug_blob`) when sibling paths are referenced and `>= 256` bytes are saved, providing deterministic `project_payload_by_jsonpaths()` runtime projection.
   - *On `acme_invoice_pipeline`:* Drops `raw_ocr_dump` and `debug_trace` leaving `intake_parser` because downstream nodes only consume `vendor`, `amount`, `currency`.
2. **Large-Blob Offload (`handoff_artifact_<node>`):** Flags any runtime `output_payload` field `>= 2048` bytes (`artifact_byte_threshold`) and replaces raw inline propagation with content-addressed `artifact://sha256/<16-hex>` handles resolved via `ArtifactStore`, marking active-consumer fields `requires_shadow_validation=True`.

#### Engine 7 — Deep Context-Bloat & Control-Flow Forensics (`awo/optimizers/context_bloat.py`, `context_lenses_a.py`, `context_lenses_b.py`, `context_reasoner.py`, `context_candidates.py`)
1. **Dynamic Topology Fingerprinting (`infer_topology_fingerprint`):** Infers 5 architectural booleans strictly from universal AST data-flow (`awo/ingestion/ast_forensics.py`) and execution spans (`SpanRecord`) with zero framework or domain hardcoding: `is_multi_turn`, `has_tool_loops`, `has_retry_cycles`, `has_branching_router`, and `has_code_guards`. Always runs **Lens 1** & **Lens 2**; activates **Lenses 3–6** only when matching signals exist.
2. **Layer A — 6 Deterministic Lenses (0 LLM Tokens):**
   - **Lens 1 — Byte-Level Prefix-Cache Sabotage (`lcp_prefix_audit`):** Reconstructs wire prompts per `node_id` (excluding `< 120`-char stub outliers when real calls exist), computes exact byte-0 Longest Common Prefix tokens (`lcp_tokens`), majority line-hash `static_mass_tokens`, and key-sorted normalized JSON LCP (`lcp_tokens_sorted`). Flags `PrefixCacheFinding` when `(static_mass >= 1024 and lcp_tokens < 0.70 * static_mass)`, or `lcp_tokens_sorted > lcp_tokens + 128` (`NON_DETERMINISTIC_SERIALIZATION` cache-killer), or AST `JoinedStr`/`BinOp` dynamic-before-static interpolation (`file:line`), while reporting `cache_control` wiring and workflow `prefix_cache_eligibility_score = mean(0.75 * ratio + 0.25 * cached_wired) * 100`.
   - **Lens 2 — Causal 6-Bucket Attribution & Dead Context (`dead_context_audit`) + KV Break-Even Guard (`evaluate_cache_vs_prune`):** Segments every span into 6 universal buckets (`static_instructions`, `injected_schemas_or_tools`, `retrieved_rag_or_evidence`, `conversation_history`, `runtime_data_or_tool_outputs`, `retry_feedback`, falling back proportionally on legacy traces without raw `messages`). For every candidate block `>= 150` tokens (tools, RAG chunks, schemas, sub-sections), computes structural identifier overlap $U(B)$ against node output, `tool_calls`, and reachable downstream inputs plus output-variance sensitivity $V(B)$. Flags blocks with $U(B) < 0.02$ and $V(B) < 0.05$. **Break-Even Guard:** verifies $\text{tokens\_stripped} \cdot P_{\text{in}} > \text{invalidated\_prefix} \cdot (0.75 \cdot P_{\text{in}})$ before recommending mid-prefix dynamic removal; otherwise downgrades to `"cache_safe_suffix"` or `"deferred_tool_loader"` (`>= 3` unused tool schemas).
   - **Lens 3 — Multi-Turn Decay, Optimal Window $W^*$, Noise, Dead Compactor & Cross-Turn Leakage (`turn_decay_audit`, `context_window.py`):** Groups spans by `(session_id, turn_index)` (or multi-turn `messages` arrays). Computes OLS growth slope ($\ge 350$ tok/turn), structural noise ratio ($\ge 30\%$ raw JSON/Markdown pipe tables/HTML/stack traces), AST dead-compactor mismatch ($P_{95}(\text{history\_at\_max\_turns}) < \text{trigger\_tokens}$), cross-turn entity contamination ($\text{entities}(\text{tool\_calls}(t)) \cap \text{raw\_output}(t-1) \setminus \text{user\_input}(t)$), and empirical lookback recall across $w \in [1..8]$ (`compute_optimal_history_window`), calibrating smallest $W^*$ achieving $\ge 95\%$ recall instead of a fixed constant. Prescribes JetBrains-style **deterministic observation masking** beyond $W^*$ (`preserves_error_signals=True` so error records are never scrubbed).
   - **Lens 4 — Cyclic Retry Blast-Radius & Blind Validators (`retry_blast_radius`):** Finds all directed cycles via DFS over `WorkflowGraph.edges` + trace revisit sequences. Flags cycles where cumulative replay multiplier $\sum \bar{T}_{\text{prompt}}(w) / \bar{T}_{\text{prompt}}(u) > 1.5\text{x}$, idempotent retry loops (identical input + failing output SHA-1 across consecutive attempts), blind validators (`reads_root_input == False`), and brittle English apology fallback lists (`>= 2` matches in AST).
   - **Lens 5 — Branch-Conditioned Context Entropy (`branch_variance_audit`):** Computes a Branch x Context-Section utilization matrix for nodes invoked across $\ge 2$ `branch_label`s; flags `>= 150`-token sections having `0%` usage on lightweight branches (`zero_util_branches`) and `> 0%` on heavy branches (`Kitchen-Sink Scoping`), gated by `evaluate_cache_vs_prune`.
   - **Lens 6 — AST Guard & Rule Pairing (`extract_guard_and_rule_pairs`):** Collects Python Pydantic `BaseModel`/`Literal`/`@model_validator`, TS Zod (`z.object`/`z.enum`), `response_format`, and `try/except` sanitizers vs. imperative prompt sentences (`MUST`, `NEVER`, `ALWAYS`, `DO NOT`, `ONLY`).
3. **Layer B — Selective Hybrid Reasoning (`context_reasoner.py`):** Sends ONLY Layer A flagged items packed via `budget_packer` into `<= 2,400`-char evidence cards (`max <= 12` cards/audit, `temperature=0.0`, strict JSON) to TypeSafe JEV (`typesafe/jev-1.14`, accepting $\ge 0.85$ / $\le 0.15$ fast-pass confidence) and active `GeminiProvider` / `OpenRouterProvider`, ranking prescriptions by $\text{priority\_score} = \text{expected\_tokens\_saved} \cdot \max(0.2, 1 + \text{latency\_pct}/100) \cdot \text{safety\_confidence}$ (with clean offline deterministic fallback).
4. **Fixed-Point Convergence, Counterfactual Layer C Gate & 8-Section Report (`context_bloat.py`, `context_candidates.py`, `context_audit.py`):** Runs bounded passes (`max_passes=3`, early stop when `new_findings == 0` or `delta < 1.0%`), projecting virtual fixes onto cloned IR/traces between passes and verifying mathematical idempotence (`idempotent_remaining_findings == 0`). `verify_context_candidates_counterfactually()` runs `VerificationGate` (`max_decision_flips=0`, `min_tier0_pass_rate=1.0`) — auto-reverting and locking any failing block into `CausalPinLedger` as `CAUSALLY_REQUIRED`.
   - *On multi-turn `LangGraph` + bloated tool/schema test (`multi_arch1`):* Strips 8 unused tools + unsorted schema breaks + dead compactor (`MAX_TURNS=6 < TRIGGER_TOKENS=4000`) + blind cyclic validator + Pydantic-duplicated prompt rules across Pass 1 (`7,793` tokens) -> Pass 2 (`0` new findings), achieving `idempotent_remaining_findings = 0`.

### 4.4 Cross-Engine Conflict Resolution & Pareto Frontier (`awo/optimizers/orchestrator.py`)

`OptimizationOrchestrator.build_plan()` prevents incompatible optimizations from stacking illegally:
1. **Coupled Sequential Execution (`orchestrator.py`):** Runs **Engine 7 (`analyze_context_bloat`) BEFORE Engine 2 (`analyze_model_routing`)**, computing post-bloat `effective_prompt_tokens` per node (capped at `<= 0.70` raw tokens) so Engine 2 never prices already-stripped bloat tokens or double-counts token-times-price reductions.
2. **Conflict Graph (`detect_plan_conflicts`):** Any node targeted by `deterministic_compile` or `prune_passthrough` conflicts with all other optimizations (including `context_bloat`) on that node; any chain merged by `dp_chain_consolidation` conflicts with per-node `model_routing`, `parallelization`, `data_handoff`, and `context_bloat` candidates inside that group. AgentPrune `topo_edge_prune_<src>_to_<dst>` conflicts with `handoff_proj_<src>_to_<dst>` / `handoff_nested_<src>_to_<dst>`; `handoff_artifact_<prod>` conflicts with overlapping `handoff_nested_<prod>_to_*`. Additionally, Engine 7 prevents double-counting across engines: `ctx_prefix_sabotage_{nid}` conflicts with `cache_prefix_{nid}` (never `cache_semantic_{nid}`); `ctx_rule_dedup_{nid}` and `ctx_branch_scope_{nid}` conflict with `prompt_opt_{nid}`; and `ctx_dead_context_{nid}` / `ctx_turn_masking_{nid}` conflict with `handoff_artifact_{nid}` or overlapping `handoff_proj_*` fields.
3. **Confidence-Weighted Greedy Bundle, Baseline Cap & Speculative Pareto Isolation:** Sorts non-negative-savings candidates by `(savings_usd_per_1k * 100 + latency_reduction_pct * 0.5) * confidence`, caps combined savings at `<= 100%` of each node's baseline cost, excludes negative-USD speculative trade-offs from `estimated_total_monthly_savings_usd`, and computes the 3-objective **Non-Dominated Pareto Frontier** (`savings_usd`, `latency_reduction_pct`, `-risk_tier`).

### 4.5 Lossless AST Codemods (`awo/codemods/python_codemod.py`, `awo/codemods/ts_codemod.py`)

Why LibCST instead of full-file LLM rewrites? Concrete Syntax Trees preserve every comment, docstring, whitespace, and unrelated line while rewriting only verified AST nodes:
- **Scope Tracking:** `visit_FunctionDef` / `leave_FunctionDef` matches edits strictly inside the target `node_id` function.
- **Targeted Rewrites:** `leave_Call` injects `base_url=...` (OpenAI/AsyncOpenAI/Groq) and rewrites `model="..."` SDK kwargs; `leave_DictElement` rewrites raw HTTP JSON `{"model": "..."}` dicts; `leave_SimpleString` swaps exact compressed prompts.
- **Safety Gate:** Every rewritten file must pass `ast.parse(new_source)` before generating git-compatible `unified_diff`s (rejecting invalid transforms automatically). Works identically on multi-file repos and single dropped files.

### 4.6 4-Tier Behavioral Equivalence Gate & Paired Bootstrap 95% CI (`awo/evaluation/gate.py`, `awo/evaluation/equivalence.py`)

`VerificationGate.evaluate()` audits `(baseline_output, optimized_output)` shadow sample pairs before rollout:
1. **Tier 0 (`min_tier0_pass_rate = 1.0`):** Zero runtime errors; valid JSON/schema parity whenever baseline returned JSON (`0` LLM calls).
2. **Tier 1 (`min_tier1_score = 0.80`, `max_decision_flips = 0`):** Flattens canonical JSON structures (ignoring dynamic UUID/timestamp noise), scores structural key/value F1 + numeric tolerance, and enforces **exact equality AND symmetrical key presence on boolean/enum decision leaves** (`(kb - ko) | (ko - kb)` — both flipped values and dropped/added decision keys count as flips). If even **1 sample flips**, the candidate is immediately **REJECTED** (`0` LLM calls).
3. **Tier 2 (`min_tier2_cosine = 0.75`):** Computes local TF-IDF cosine similarity over unstructured prose (`0` LLM calls).
4. **Tier 3 (Optional, `min_tier3_judge_score = 0.75`):** `build_openrouter_judge_callable()` sends **only** `pack_json_diff(a, b, max_chars=2400)` first to TypeSafe JEV (`typesafe/jev-1.14`, accepting fast-pass confidence `>= 0.85` / `<= 0.15`), falling back to OpenRouter fast tier. `evaluate_swap_consistent_pair()` evaluates both `(A, B)` and `(B, A)` orderings to defeat LLM position bias, and `grey_zone_only=True` skips obvious deterministic passes/failures to minimize judge spend.
5. **Exact Clopper-Pearson Bounds & Clustered Paired Bootstrap 95% CI (`clopper_pearson_ci`, `clopper_pearson_upper_error`, `paired_bootstrap_ci`):** Computes exact stdlib binomial bounds (`tier0_pass_ci95_low`, `decision_flip_rate_ci95_high`) without `scipy`, resamples grouped spans via session-level cluster bootstrap when `cluster_id` groups multiple samples (`clustered_bootstrap_used=True`, `cluster_count`), and selects non-dominated verified configs (`select_pareto_verified_configs`).

### 4.7 Runtime Proxy, Two-Tier Semantic Cache, Pools & SHA-256 Ledger

- **Embedded & Standalone Live Proxy (`awo/gateway/runtime_router.py`, `awo/gateway/proxy.py`, `Target-MAS-Dataset-main/api/services/enterprise_service.py`):** OpenAI-compatible `/chat/completions` checks `TwoTierSemanticCache`, resolves a `RuntimeRoutePlan` via `RuntimeRouter` (`<5ms` SQLite pin lookup from `ModelRoutingLedger`, tool-safe live OpenRouter catalog routing, native `models: [...]` fallback arrays, and `:nitro`/`:floor`/ZDR routing), executes 1-hop cascade escalation on malformed JSON/empty tool calls/refusals, serves live `GET /v1/models` from `OpenRouterCatalogClient`, and records calls into `SessionStore` + `SavingsLedger`.
- **`TwoTierSemanticCache` (`awo/providers/cache.py`):** SQLite WAL `llm_cache` checks Tier-1 `SHA-256` exact match (`compute_exact_key` keyed by `(tenant_id, prefix_hash, response_format_hash, user_text)`), then Tier-2 TF-IDF cosine (`threshold=0.92`, `TTL=86400s`) strictly within matching `(tenant_id, prefix_hash, response_format_hash)` and identical `_entity_signature` (numbers, IDs, dates, negation tokens), migrating legacy DB schemas idempotently. Cache hits return in `~0.5 ms` at zero upstream token cost.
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

# 4. Run AST Size (<= 350 lines in awo/) & Unused-Import Audit + tests_awo (65 tests)
.\.venv\Scripts\python.exe -m pytest tests_awo -v --tb=short

# 5. Run Target-MAS Backend Suite (229 non-smoke tests)
Set-Location Target-MAS-Dataset-main; ..\.venv\Scripts\python.exe -m pytest tests -m "not smoke" -v --tb=short

# 6. Run Frontend TypeCheck, Vitest (5 files / 14 tests) & Production Build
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
- **Phase 12 — Repository Hygiene & Dead-Artifact Cleanup (`Current v2.1.3`)**: Removed `102` redundant/stray files (~`14.6 MB`: `JEV_testing/`, duplicate `deploy/Dockerfile`, unused `frontend/public/demo-data/`, `scripts/export_static_demo_data.py`, `launch_phoenix.bat`, `run_workflow.bat`, stale `worklow_traces_csv/`), pointed `deploy/docker-compose.yml` at root `Dockerfile`, stripped unused top-level imports across `tests_awo/` (`0` remaining) and `optimization_agent/` (preserving test-patched `GroqConsolidationClient` exports), and re-verified all suites (**65/65 `tests_awo`**, **229/229 `Target-MAS`**, **5/5 frontend suites / 14 tests**, **0 unused imports** in `awo/`, `tests_awo/`, `api/`).
