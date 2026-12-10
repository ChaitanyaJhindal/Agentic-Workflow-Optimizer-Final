# AWO (Agentic Workflow Optimizer) v2.1 — SYSTEM BRAIN & SINGLE SOURCE OF TRUTH

> **LAST UPDATED**: 2026-12-10
> **VERSION**: `2.1.0` (Dynamic Zero-Hardcode 2D Pixel Office + Universal Drop-Anything + 3-Option Enterprise Control Plane)
> **VERIFIED STATUS**: `tests_awo`: **32 passed** | `Target-MAS-Dataset-main/tests -m "not smoke"`: **229 passed (3 smoke deselected)** | Frontend (`tsc`, `vitest`, `vite build`): **5 test files / 14 tests passed**
> **MAINTAINER PROTOCOL**: Mandatory session onboarding & auto-update register for every AI coding agent working on this repository.

---

## MANDATORY AGENT DIRECTIVE (STRICT PROTOCOL)

1. **READ THIS FILE FIRST**: Before proposing or applying edits in any session on this codebase, read `BRAIN.md` completely so architectural boundaries, isolation rules, schemas, and resolved pitfalls are respected.
2. **PROVIDER ISOLATION INVARIANT (NON-NEGOTIABLE)**:
   - **Optimizer, Evaluators & TypeSafe JEV Layer** (`awo/` + `Target-MAS-Dataset-main/optimization_agent/` + `Target-MAS-Dataset-main/api/routes/enterprise.py`): Uses **OpenRouter** (`OPENROUTER_API_KEY`, `typesafe/jev-1.14`, throughput routing) via `awo/providers/openrouter.py` and `Target-MAS-Dataset-main/optimization_agent/llm_client.py` (`GroqConsolidationClient` fallback preserved only when OpenRouter is unconfigured or explicitly injected in unit tests).
   - **Target MAS Dataset Agents & Sandbox Execution** (`Target-MAS-Dataset-main/Agents/*`, `Target-MAS-Dataset-main/common/*`, `Target-MAS-Dataset-main/main.py`, `Target-MAS-Dataset-main/optimization_agent/sandbox/runtime/runner.py`): Strictly isolated on **Groq** (`GROQ_API_KEY_1..20` / `create_target_agent_provider()`). **NEVER** inject `OPENROUTER_API_KEY` into `Target-MAS-Dataset-main/Agents/`, `Target-MAS-Dataset-main/common/`, or `sandbox/runtime/runner.py`.
3. **FRAMEWORK-FREE `awo/` CORE INVARIANT**: Zero `crewai`, `langgraph`, `litellm`, or PyTorch imports are allowed inside `awo/` (enforced by `tests_awo/test_providers_and_engine.py::test_zero_legacy_framework_imports_in_awo`).
4. **MODULARITY & HYGIENE INVARIANT**: Every `.py` file under `awo/` MUST remain **<= 350 lines** with **0 unused top-level imports**. Never leak raw API keys (`sk-or-v1-...`, `gsk_...`, Bearer tokens) in code, tests, docs, HTTP responses, or `ActivityLog`.
5. **PROTECTED BENCHMARK BASELINE ARTIFACT**: Never overwrite or mutate `Target-MAS-Dataset-main/reports/recruitment_screening_optimization_report.json` (verified SHA-256: `5B1826AD5481EEFB1E2BE8E9AE74AB5E6BCA9BE613FD0A86E5B37269CDD26AC2`).
6. **WINDOWS SHELL COMPATIBILITY**: Workspace runs on Windows PowerShell 5.1 — use `;` (not `&&` / `||`) and invoke Python with `.\.venv\Scripts\python.exe`.
7. **SESSION END UPDATE**: Any structural edit, new module, route change, or bug fix MUST update the corresponding sections and Section 9 Evolution Log of `BRAIN.md`.

---

## Table of Contents

- [1. High-Level System Architecture & Data Flow](#1-high-level-system-architecture--data-flow)
- [2. Architectural Decisions & Tradeoffs (ADRs)](#2-architectural-decisions--tradeoffs-adrs)
- [3. Complete Project File Inventory](#3-complete-project-file-inventory)
- [4. Core Algorithms, Formulas & Pipelines](#4-core-algorithms-formulas--pipelines)
- [5. API, WebSocket, MCP & CLI Contracts](#5-api-websocket-mcp--cli-contracts)
- [6. Configuration, Environment Variables & Security Controls](#6-configuration-environment-variables--security-controls)
- [7. Known Gotchas & Defensive Coding Rules](#7-known-gotchas--defensive-coding-rules)
- [8. Execution, Demo & Verification Playbook](#8-execution-demo--verification-playbook)
- [9. Chronological Evolution Log](#9-chronological-evolution-log)

---

## 1. High-Level System Architecture & Data Flow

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
   |         6-ENGINE PARETO OPTIMIZER, CODEMODS & EQUIVALENCE GATE        |
   |  1. Caching (prefix + semantic cluster)  4. Prompt Opt (GEPA-lite)    |
   |  2. Model Routing (FrugalGPT cascade)    5. Topology (DP + rule->code)|
   |  3. Parallelization (purity + CPM)       6. Handoff (JSONPath + Store)|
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
| **`awo/` Platform Core, Proxy, Judges, `TraceAnalyst`, `PRLinter`** | **OpenRouter** (or explicit caller `provider="groq"`) | `openai/gpt-oss-120b` (reasoning), `openai/gpt-oss-20b` (fast), `openai/gpt-4.1-mini` (autofix), `openai/gpt-4.1-nano`, `google/gemini-2.5-flash-lite` | `OPENROUTER_API_KEY` |
| **Model Selection JEV System One** | **OpenRouter-first** -> direct TypeSafe fallback | `typesafe/jev-1.14` (`https://openrouter.ai/api/v1/systemone`) | `OPENROUTER_API_KEY` (fallback `TYPESAFE_API_KEY`) |
| **`Target-MAS-Dataset-main/optimization_agent/*` Judges & Combiners** | **OpenRouter** (`OptimizerLLMClient`, SQLite SHA-256 cached; `GroqConsolidationClient` kept only for explicit test mocks) | `openrouter_fast_model` / `openrouter_reasoning_model` | `OPENROUTER_API_KEY` |
| **`Target-MAS-Dataset-main/Agents/*`, `common/*`, `sandbox/runtime/runner.py`** | **Groq 20-Key Pool** (strictly isolated) | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3-32b` (replay/target execution) | `GROQ_API_KEY_1..20` via `create_target_agent_provider()` / `GroqKeyManager` |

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
| `skills/awo-optimize/SKILL.md` | 70L | Attachable AI coding agent skill defining the 5-step Edit-Then-Verify loop, MCP tools, CLI commands, and safety guardrails. |
| `deploy/docker-compose.yml` | 36L | Docker services `awo-proxy` (`:8100`) and `awo-workplace-api` (`:8000`) sharing `awo_data` volume. |
| `deploy/Dockerfile` | 0L | Placeholder Dockerfile (currently 0 lines empty stub; needs authoring before container image builds). |
| `JEV_testing/run_jev_workflow.py` | 218L | Standalone benchmark/verification harness for testing TypeSafe JEV model-selection calls. |
| `Ingestion_Traces_final/Ingestion_Traces/` | Dir | Recorded runtime execution traces across all 11 workflows (`contract_review`, `customer_support`, `expense_reimbursement`, `incident_triage`, `inventory_replenishment`, `invoice_processing`, `market_research`, `order_fulfillment_synthetic`, `procurement_supplier_selection`, `recruitment_screening`, `sales_lead_qualification`). |

### 3.2 Core Platform Package (`awo/` — 60 Python Files, All `<= 350` Lines)

#### Entrypoints, Configuration, IR & Engine
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/__init__.py` | 32L | Public SDK facade (`__version__ = "2.1.0"`): exports `AWOSettings`, `AWOOptimizer`, `optimize_anything`, `create_provider`, `create_target_agent_provider`, `AsyncDAGEngine`. |
| `awo/config.py` | 208L | `AWOSettings`, `mask_secret`, `scrub_secrets`, `discover_groq_key_entries`; Pydantic settings loading `.env`, honoring `AWO_SKIP_DOTENV=1`, tiered OpenRouter/JEV config. |
| `awo/drop_in.py` | 298L | `AWOOptimizer`, `optimize_anything`, `_extract_zip_safely`, `_looks_like_trace_json`; universal orchestrator running 6 visual pipeline stages + `PRLinter` + `ActivityLog` + `SessionStore` sync. |
| `awo/cli.py` | 175L | `main`; 8 CLI subcommands: `scan`, `analyze`, `optimize`, `drop`, `query`, `proxy`, `savings`, `mcp`. |
| `awo/ir/__init__.py` | 33L | Exports canonical IR Pydantic models. |
| `awo/ir/models.py` | 210L | `ModelConfig`, `PromptTemplate`, `ToolSpec`, `AgentNode`, `DataEdge`, `WorkflowGraph`, `SpanRecord`, `ExecutionTrace`, `NodeTelemetryStats`, `WorkflowStats`, `OptimizationCandidate`, `OptimizationPlan`, `VerificationReport`. |
| `awo/engine/__init__.py` | 18L | Re-exports DAG engine, checkpoints, event bus, and activity telemetry. |
| `awo/engine/activity_log.py` | 201L | `ActivityLog`, `emit_activity`; cross-process SQLite WAL telemetry table `awo_activity_events` with automatic secret scrubbing & `since_id` tailing. |
| `awo/engine/session_store.py` | 296L | `SessionStore`, `compact_traces_for_session`, `save_dynamic_session`, `record_proxy_session_call`, `attach_verification_to_session`; WAL SQLite store (`awo_sessions`) persisting latest analyzed codebases across Drop, MCP, Proxy & PR Bot and emitting `"session_updated"` WS sync events. |
| `awo/engine/dag.py` | 189L | `AsyncDAGEngine`, `DAGNode`, `DAGCycleError`; zero-framework topological parallel wave execution with HITL pause/resume checkpoints. |
| `awo/engine/events.py` | 80L | `EngineEvent`, `EventBus`; async secret-scrubbing pub/sub event emitter. |
| `awo/engine/state.py` | 109L | `CheckpointStore`, `WorkflowRunState`; SQLite-persisted DAG pause/resume checkpoints. |

#### Ingestion, Correlation, Indexing & Data Analyst
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/ingestion/__init__.py` | 24L | Exports polyglot analyzer, trace collectors, generic synthesis, and correlator. |
| `awo/ingestion/code_analyzer.py` | 210L | `PolyglotCodeAnalyzer`, `_scan_ipynb_file`; coordinates `.py`, `.ipynb` (notebook cell extraction), `.ts/.tsx/.js/.mjs/.jsx/.cjs`, prompts, and polyglot code. |
| `awo/ingestion/python_parser.py` | 346L | `scan_python_file`; Python AST extractor detecting CrewAI, LangGraph, PydanticAI, OpenAI, Anthropic, Groq, Google SDK, and `requests`/`httpx` calls, tool purity, and prompt slots. |
| `awo/ingestion/ts_parser.py` | 91L | `scan_ts_file`; regex/structural extractor for TypeScript/JavaScript AI SDK (`ai`, `@ai-sdk/*`, `openai`, `anthropic`, `fetch` to OpenRouter/OpenAI). |
| `awo/ingestion/prompt_scanner.py` | 226L | `scan_prompt_file`, `_scan_generic_code_file`; parses `.yaml/.yml`, `.json`, `.toml`, `.md/.txt/.prompt/.jinja/.j2`, plus polyglot HTTP/model calls in `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`. |
| `awo/ingestion/shared.py` | 283L | `SKIP_DIRS`, `is_validation_name`, `build_prompt_template`, AST/tool purity helpers shared across parsers. |
| `awo/ingestion/runtime_collector.py` | 333L | `ingest_traces`; normalizes OTel `resourceSpans`, AWO Proxy spans, single/multi Target-MAS legacy JSON traces, or unknown formats into `ExecutionTrace`. |
| `awo/ingestion/generic_traces.py` | 271L | `import_generic_traces`, `synthesize_graph_from_traces`; flexible alias mapping for arbitrary CSV/JSONL/NDJSON trace files and trace-only DAG graph construction. |
| `awo/ingestion/correlator.py` | 244L | `correlate_static_and_runtime`; joins `WorkflowGraph` nodes with `ExecutionTrace` spans, calculates cost shares, prefix cacheability, determinism scores, and CPM critical path. |
| `awo/indexing/__init__.py` | 27L | Exports `TraceIndex`, `HybridSearchIndex`, and all budget packers. |
| `awo/indexing/trace_index.py` | 339L | `TraceIndex`; SQLite WAL 5-table relational index (`traces`, `spans`, `nodes`, `edges`, `field_stats`), DataFrame extraction, schema profiling, stratified trace sampling. |
| `awo/indexing/search_index.py` | 121L | `HybridSearchIndex`; 70% TF-IDF cosine + 30% symbol overlap index returning strict Top-K relevant workflow nodes/files/spans. |
| `awo/indexing/budget_packer.py` | 343L | `minified_json`, `clip_on_line_boundary`, `summarize_value`, `pack_field_profiles`, `pack_json_diff`, `pack_agent_evidence_card`, `dedupe_prompt_group`, `pack_trace_summary`. |
| `awo/analyst/__init__.py` | 5L | Exports `TraceAnalyst`, `validate_ast_safety`. |
| `awo/analyst/trace_analyst.py` | 346L | `TraceAnalyst`, `validate_ast_safety`; runs 6 zero-token SQL/Pandas telemetry recipes (`cost_pareto`, `latency_bottlenecks`, `handoff_bloat`, `error_clusters`, `cache_opportunities`, `retry_loops`) and AST-whitelisted LLM Pandas Q&A. |

#### Optimization Engines, Codemods, Evaluation, Sandbox & Enterprise Surfaces
| File | Lines | Key Classes / Functions & Responsibilities |
| :--- | ---: | :--- |
| `awo/optimizers/__init__.py` | 31L | Exports all 6 optimization analyzers + orchestrator helpers. |
| `awo/optimizers/caching.py` | 168L | `analyze_caching_opportunities`; volatile prefix rearrangement (`{today}`/`{timestamp}` decoupling) + semantic duplicate cluster ROI. |
| `awo/optimizers/model_routing.py` | 183L | `score_task_complexity`, `analyze_model_routing`; FrugalGPT direct fast-tier routing (`<=0.42`), 2-stage cascade (`0.42..0.65`), and medium-tier Pareto routing. |
| `awo/optimizers/parallelization.py` | 139L | `analyze_parallelization`; def-use DAG independence + side-effect purity barrier + CPM Amdahl speedup scoring. |
| `awo/optimizers/prompt_opt.py` | 209L | `count_tokens`, `compress_prompt_preserving_invariants`, `analyze_prompt_optimization`, `build_openrouter_reflect_fn`; `tiktoken` compression guarding JSON keys/slots/MUST-NEVER invariants. |
| `awo/optimizers/topology.py` | 220L | `analyze_topology`; pass-through node pruning, regex/schema rule-to-code compilation, and DP adjacent-chain consolidation blocking validation-gate merges. |
| `awo/optimizers/handoff.py` | 174L | `ArtifactStore`, `analyze_data_handoffs`; recursive JSONPath def-use field projection & artifact pointer substitution for oversized blobs. |
| `awo/optimizers/orchestrator.py` | 183L | `detect_plan_conflicts`, `select_pareto_candidates`, `OptimizationOrchestrator`; synthesizes 6 engines, resolves topology vs routing conflicts, computes Non-Dominated Pareto Frontier. |
| `awo/codemods/__init__.py` | 11L | Exports Python & TS codemod functions. |
| `awo/codemods/python_codemod.py` | 267L | `CodemodResult`, `build_unified_diff`, `apply_python_codemods`, `apply_codemods_to_repo`; LibCST lossless AST transformer (`leave_Call`, `leave_DictElement`, `leave_SimpleString`, single-file support). |
| `awo/codemods/ts_codemod.py` | 120L | `apply_ts_codemods`; comment-preserving JS/TS model swap, Vercel/OpenAI SDK `baseURL` injection, and prompt diff emission. |
| `awo/evaluation/__init__.py` | 23L | Exports equivalence metrics, `VerificationGate`, `GateThresholds`, OpenRouter judge builder. |
| `awo/evaluation/equivalence.py` | 281L | `compute_tier1_equivalence`, `compute_tier2_cosine`, `evaluate_swap_consistent_pair`, `paired_bootstrap_ci`; ID-safe flattening, decision leaf matching, TF-IDF cosine, A/B swap judging. |
| `awo/evaluation/gate.py` | 248L | `GateThresholds`, `VerificationGate`, `select_pareto_verified_configs`, `build_openrouter_judge_callable`; 4-tier acceptance gate using diff-only `pack_json_diff`. |
| `awo/sandbox/__init__.py` | 12L | Exports sandbox & shadow runner classes. |
| `awo/sandbox/code_sandbox.py` | 124L | `compute_tree_hashes`, `SandboxTestResult`, `IsolatedCodeSandbox`; temp workspace copy, codemod patching, pytest/tsc verification, source-hash invariance proof. |
| `awo/sandbox/shadow_runner.py` | 143L | `ShadowSamplePair`, `ShadowReplayResult`, `ShadowReplayRunner`; async concurrent replay for shadow baseline vs optimized pairs. |
| `awo/providers/__init__.py` | 39L | Exports `BaseLLMProvider`, `create_provider`, `create_target_agent_provider`, `GroqPoolProvider`, `OpenRouterProvider`, `TwoTierSemanticCache`. |
| `awo/providers/base.py` | 320L | `MODEL_PRICING_CATALOG`, `ModelPricing`, `LLMRequest`, `LLMResponse`, `UsageMetrics`, `ProviderError`, `OpenRouterConfigError`, `ProviderExhaustedError`, `create_provider`, `create_target_agent_provider`, `estimate_cost_usd`. |
| `awo/providers/openrouter.py` | 205L | `OpenRouterProvider`; OpenRouter completions (`provider: {"sort":"throughput"}`, `cache_control`, `reasoning_tokens` capture, HTTP `402` fast-fail) + `call_jev` (`typesafe/jev-1.14`). |
| `awo/providers/groq_pool.py` | 308L | `GroqPoolProvider`; header-aware token bucket + least-loaded slot scheduler across up to 20 keys with HTTP 429/TPD cooldown & failover. |
| `awo/providers/groq_slots.py` | 134L | `parse_duration_seconds`, `GroqKeySlot`; parses Go-style Groq retry/reset headers (`2m3s`, `500ms`) & computes effective slot headroom score. |
| `awo/providers/cache.py` | 250L | `canonical_prompt_text`, `compute_exact_key`, `compute_prefix_hash`, `TwoTierSemanticCache`; SQLite WAL Tier-1 SHA-256 exact match + Tier-2 TF-IDF cosine cache (`0.92`). |
| `awo/billing/__init__.py` | 5L | Exports `SavingsLedger`, `SavingsEntry`. |
| `awo/billing/savings_ledger.py` | 327L | `SavingsLedger`, `SavingsEntry`, `_compute_entry_hash`; immutable SHA-256 hash-chained SQLite savings ledger, chain integrity audit & 20% gain-share invoicing. |
| `awo/gateway/__init__.py` | 5L | Exports `create_proxy_app`. |
| `awo/gateway/proxy.py` | 345L | `ChatCompletionRequest`, `_choose_routed_model`, `create_proxy_app`; OpenAI-compatible `/v1/chat/completions`, `/v1/models`, `/v1/awo/*` live caching + routing + `ActivityLog` + `SessionStore`. |
| `awo/mcp/__init__.py` | 28L | Exports `create_awo_mcp_server`, `handle_mcp_jsonrpc`, `mcp_endpoint_info`, and all 8 `tool_awo_*` callables. |
| `awo/mcp/http_transport.py` | 91L | `handle_mcp_jsonrpc`, `mcp_endpoint_info`; Streamable HTTP JSON-RPC 2.0 adapter (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) for hosted `/mcp`. |
| `awo/mcp/server.py` | 334L | `create_awo_mcp_server` (`MCPServer`), 8 async-safe MCP tools supporting both local paths and remote inline `source_files_json` payloads with `"mcp_agent"` activity & `SessionStore` sync. |
| `awo/integrations/__init__.py` | 1L | Integration namespace marker. |
| `awo/integrations/github_app/__init__.py` | 6L | Exports `PRLinter`, `PRLintReport`, `PRCreator`, `PRPatchBundle`. |
| `awo/integrations/github_app/pr_linter.py` | 90L | `PRLinter`, `PRLintReport`; scans repos/snippets and formats Markdown PR audit tables with USD/month projections plus graph/stats capture. |
| `awo/integrations/github_app/pr_creator.py` | 102L | `PRCreator`, `PRPatchBundle`; validates patches inside `IsolatedCodeSandbox` and optionally opens GitHub PRs via REST API. |

### 3.3 `awo` Test Suite (`tests_awo/` — 9 Files, 32 Tests)

| File | Lines | Verified Test Coverage |
| :--- | ---: | :--- |
| `tests_awo/conftest.py` | 15L | Autouse fixture isolating `AWO_STORAGE_DIR` per test into `tmp_path/.awo_data`. |
| `tests_awo/test_codemods_and_gate.py` | 177L | LibCST/TS lossless codemods preserving comments, `IsolatedCodeSandbox` SHA-256 hash invariance + pytest execution, Shadow Replay + 4-Tier Gate. |
| `tests_awo/test_dynamic_office_sessions.py` | 173L | Dynamic session empty default (`[]`), Option 1 multipart upload & name inference, HITL scope approval, DELETE, Option 2 `/mcp` + `WS /ws/enterprise` live sync + 4-Tier gate attachment, Option 3 Live Proxy + PR Lint sessions, and `AWO_API_KEY` enforcement. |
| `tests_awo/test_enterprise_surfaces.py` | 295L | `SavingsLedger` SHA-256 chain & tamper detection, Proxy routing/cache/billing headers, `PRLinter`/`PRCreator`, CLI/MCP tools, FastAPI `/api/v2` health/pool/scan/optimize/savings & traversal block. |
| `tests_awo/test_enterprise_visual_platform.py` | 197L | `ActivityLog` secret scrubbing & `since_id` tailing; `.zip` (with zip-slip rejection), `.ipynb`, `.go`, `.toml`, arbitrary JSON traces; `/api/v2/drop/upload`, `/api/v2/query`, `/api/v2/skill`, `/api/v2/verify` (pass + Tier-1 flip), `/api/v2/pr-lint`, `/api/v2/proxy/v1/chat/completions` (MISS->HIT + ledger increment), `/api/v2/activity`, `WS /ws/enterprise`. |
| `tests_awo/test_indexing_and_analyst.py` | 349L | Drop-anything unstructured repo + CSV trace-only synthesis, `TraceIndex` + `HybridSearchIndex` + sandboxed `TraceAnalyst` AST safety, `budget_packer` token reduction verification, OpenRouter provider isolation & HTTP 402 fast-fail. |
| `tests_awo/test_ingestion.py` | 220L | Polyglot Python/CrewAI/PydanticAI/TS parsing, tool purity classification, OTel/Proxy/legacy trace normalization, CPM correlation. |
| `tests_awo/test_optimizers.py` | 272L | Individual guardrails & outputs across all 6 engines + `OptimizationOrchestrator` Pareto selection & conflict resolution. |
| `tests_awo/test_providers_and_engine.py` | 378L | `AWOSettings` secret masking & test isolation, Go duration parsing, 50-concurrent `GroqPoolProvider` calls + 429 failover, mocked `OpenRouterProvider`, `TwoTierSemanticCache`, `AsyncDAGEngine` HITL waves, zero legacy imports assertion. |

### 3.4 FastAPI Control Plane (`Target-MAS-Dataset-main/api/` — 19 Python Files)

| File | Lines | Key Symbols & Role |
| :--- | ---: | :--- |
| `Target-MAS-Dataset-main/api/__init__.py` | 1L | Package marker. |
| `Target-MAS-Dataset-main/api/main.py` | 175L | `create_app`; FastAPI factory, Render/localhost CORS (`expose_headers` for `X-AWO-*`), unauthenticated `/health`, `AWO_API_KEY`-protected `/mcp` (Streamable HTTP JSON-RPC) + `/ws/enterprise`, mounts 5 routers. |
| `Target-MAS-Dataset-main/api/routes/__init__.py` | 15L | Exports `agents_router`, `enterprise_router`, `experiments_router`, `reports_router`, `workflows_router`. |
| `Target-MAS-Dataset-main/api/routes/enterprise.py` | 636L | All `/api/v2/*` routes: `health`, `pool`, `activity`, `skill`, `sessions`, `sessions/latest`, `sessions/{id}`, `sessions/{id}/approve`, `scan`, `optimize`, `drop`, `drop/upload`, `query`, `verify`, `pr-lint`, `proxy/v1/*`, `savings`. |
| `Target-MAS-Dataset-main/api/routes/workflows.py` | 81L | `/api/workflows`: inventory, overview, fixed historical baseline traces, candidate review, HITL scope approval. |
| `Target-MAS-Dataset-main/api/routes/agents.py` | 22L | `/api/agents/{workflow_id}` agent metadata & telemetry. |
| `Target-MAS-Dataset-main/api/routes/experiments.py` | 73L | `/api/experiments`: list, start sandbox experiment, status, results, event replay. |
| `Target-MAS-Dataset-main/api/routes/reports.py` | 21L | `/api/reports/{experiment_id}` downloadable JSON + Markdown bundle. |
| `Target-MAS-Dataset-main/api/schemas/__init__.py` | 23L | Schema re-exports. |
| `Target-MAS-Dataset-main/api/schemas/agent.py` | 66L | `AgentProfile`, `WorkflowSummary`, `WorkflowOverviewResponse`, `WorkflowReviewResponse`, `ApproveScopeRequest`. |
| `Target-MAS-Dataset-main/api/schemas/events.py` | 16L | `OfficeEvent`. |
| `Target-MAS-Dataset-main/api/schemas/experiment.py` | 148L | `BaselineResponse`, `QualityCriteriaInput`, `EquivalenceCriteriaInput`, `ExperimentStartRequest`, `ExperimentStatusResponse`, `ExperimentResultsResponse`. |
| `Target-MAS-Dataset-main/api/services/__init__.py` | 7L | Exports `ArtifactService`, `EventService`, `ExperimentService`. |
| `Target-MAS-Dataset-main/api/services/dynamic_workplace_service.py` | 479L | `build_session_summary`, `build_dynamic_workplace_bundle`; projects any dynamic `SessionStore` record into Workplace `overview`, `baseline`, `review`, `results`, `report_bundle`, and `diffs`. |
| `Target-MAS-Dataset-main/api/services/enterprise_service.py` | 451L | `infer_workflow_id_from_files`, `extract_uploaded_files`, `require_enterprise_api_key`, `is_authorized_awo_key`, `build_skill_and_mcp_bundle`, `handle_embedded_proxy_completion`. |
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
| `scripts/export_static_demo_data.py` | 179L | Exports static JSON snapshots into `frontend/public/demo-data/` for Render deployment. |
| `tools/convert_traces_to_csv.py` | 385L | `TraceToCSVConverter`; converts JSON execution traces into CSV tables. |
| `main.py` / `generate_dummy_data.py` / `ARCHITECTURE.md` / `requirements.txt` / `launch_phoenix.bat` / `run_workflow.bat` | — | Target-MAS CLI runner (`cmd_list`, `cmd_run`), synthetic data generator, architecture docs, deps & Windows scripts. |

### 3.7 React + PixiJS Frontend (`Target-MAS-Dataset-main/frontend/src/` — 43 Files)

| File | Lines | Component / Purpose |
| :--- | ---: | :--- |
| `App.tsx` / `main.tsx` / `vite-env.d.ts` / `testSetup.ts` | 135 / 11 / 9 / 1L | Root app shell switching 6 tabs (`office`, `experiments`, `quality_lab`, `performance_review`, `reports`, `enterprise`) plus hosted `AWO_API_KEY` unlock bar. |
| `styles/tokens.css` / `styles/global.css` | 40 / 154L | Retro warm-paper pixel design tokens (`--bg-cream`, `--ink-primary`, `--accent-gold`, `.pixel-panel`, `.pixel-btn`, `.mono`). |
| `types/workplace.ts` / `types/enterprise.ts` | 261 / 138L | TypeScript interfaces for dynamic `DynamicSessionBundle`, 6-dimension lenses, & AWO v2.1 Enterprise control plane. |
| `services/api.ts` / `services/apiConfig.ts` / `services/staticMode.ts` / `services/sound.ts` | 168 / 78 / 367 / 49L | REST API client (`/api/v2/sessions*` + `ApiHttpError`), Render URL/WS/auth header helpers, static demo fixtures, retro WebAudio SFX. |
| `store/workplaceStore.ts` / `socketClient.ts` / `traceSimulator.ts` | 490 / 76 / 148L | Dynamic Zustand store loading exclusively from `/api/v2/sessions*` + global `WS /ws/enterprise` auto-sync, trace replay & audio engine. |
| `components/Header.tsx` / `ErrorBoundary.tsx` / `ActivityFeed.tsx` / `AgentInspector.tsx` / `DimensionLensBanner.tsx` / `DimensionToolbar.tsx` / `TraceSimulationBar.tsx` | 190 / 56 / 83 / 232 / 90 / 73 / 104L | Dynamic Codebase selector with delete/connect controls, 6-dimension toolbar (`6. Caching / KV`), Inspector w/ targeted candidates & diffs. |
| `components/enterprise/LivePipelineStream.tsx` | 250L | Live 6-stage visual pipeline stepper (`1. Ingest`..`6. Diffs & Gate`) + `WS /ws/enterprise` telemetry stream filtered by source (`Drop UI`, `MCP Agent`, `Proxy API`, `GitHub PR`). |
| `components/enterprise/DropAnythingPanel.tsx` | 556L | **Option 1 UI**: Multi-file / folder (`webkitdirectory`) / `.zip` drag-and-drop uploader, smart filename inference, Trace Analyst recipes, diff viewer, and `View in 2D Office ->` action. |
| `components/enterprise/AgentSkillMcpPanel.tsx` | 372L | **Option 2 UI**: Remote/local MCP config tabs (Antigravity, Cursor, Claude Code, Windsurf), `SKILL.md` download, 4-Tier Gate tester wired directly into session verification. |
| `components/enterprise/ProxyAndPrPanel.tsx` | 332L | **Option 3 UI**: Python/TS/cURL 1-line integration snippets, Live Proxy Playground spawning agents into the 2D Office, and GitHub PR Cost Linter. |
| `office/OfficeCanvas.tsx`, `agentSprite.ts`, `dimensionMapper.ts`, `officeAnimations.ts`, `officeLayout.ts`, `officeScene.ts`, `officeStations.ts` | 210 / 177 / 271 / 191 / 244 / 146 / 269L | PixiJS 2D animated retro office supporting dynamic agent counts (`1..N`), 6-dimension overlays (`caching` KV pills, pruned packets, parallel clusters, model tiers). |
| `pages/EnterprisePage.tsx` | 313L | Hosts live Provider/Savings KPI bar, 3 Option selector cards synced via store (`drop`, `skill_mcp`, `proxy_pr`), active option panel, and persistent `LivePipelineStream`. |
| `pages/OfficePage.tsx`, `ExperimentsPage.tsx`, `QualityLabPage.tsx`, `PerformanceReviewPage.tsx`, `ReportsPage.tsx` | 271 / 622 / 435 / 259 / 118L | Dynamic 2D Office (with zero-hardcode 3-option empty state when clean), candidate approval + diffs, quality lab, Pareto charts, and Markdown/JSON audit reports. |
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

## 4. Core Algorithms, Formulas & Pipelines

### 4.1 Universal Ingestion & Trace Synthesis (`awo/drop_in.py`, `awo/ingestion/*`)
- **Multi-Format Code & Prompt Extraction**:
  - `.py`: `python_parser.py` AST traversal (CrewAI, LangGraph, PydanticAI, OpenAI, Anthropic, Groq, Google, `requests`/`httpx`).
  - `.ipynb`: `code_analyzer.py::_scan_ipynb_file` extracts `cell_type == "code"`, strips `%`/`!` magics, and feeds Python AST scanner.
  - `.ts/.tsx/.js/.mjs/.jsx/.cjs`: `ts_parser.py` extracts Vercel `ai`, `@ai-sdk/*`, `openai`, `anthropic`, and HTTP fetch calls.
  - `.yaml/.yml/.json/.toml/.md/.txt/.prompt/.jinja/.j2`: `prompt_scanner.py` recursively extracts prompt templates (using stdlib `tomllib` for `.toml`).
  - `.go/.java/.rb/.rs/.cs/.php/.swift/.kt`: `_scan_generic_code_file` matches LLM model literals (`gpt-*`, `claude-*`, `gemini-*`, `llama-*`, `deepseek-*`, `mistral-*`, `qwen*`) and provider URLs (`openrouter.ai`, `api.openai.com`, `api.anthropic.com`, `api.groq.com`, `generativelanguage.googleapis.com`).
- **Safe Archive Unpacking (`_extract_zip_safely` & `extract_uploaded_files`)**:
  - Rejects path traversal (`..`, leading `/`, `:`), skips `SKIP_DIRS` (`.venv`, `node_modules`, `__pycache__`, `.git`), drops NUL-byte binaries, enforces **<= 500 files / <= 25 MB** uncompressed limit.
- **Universal Trace Normalization & Graph Synthesis (`runtime_collector.py`, `generic_traces.py`)**:
  - Accepts OTel `resourceSpans`, AWO Proxy traces, Target-MAS `agent_executions` (handling both list and single-dict payloads), CSV, JSONL/NDJSON, or arbitrarily named `.json` trace exports detected via `_looks_like_trace_json()` peeking keys (`"resourceSpans"`, `"agent_executions"`, `"trace_id"`, `"run_id"`, `"spans"`).
  - When traces arrive without source code, `synthesize_graph_from_traces()` reconstructs sequential observed execution edges and `AgentNode` entries directly from trace spans.

### 4.2 Token-Minimal Indexing, Budget Packing & Sandboxed Data Analyst (`awo/indexing/*`, `awo/analyst/*`)
- **`TraceIndex` SQLite Schema (`trace_index.py`)**:
  1. `traces (trace_id PK, workflow_id, source_format, status, timestamp, total_latency_ms, prompt_tokens, completion_tokens, total_tokens, total_cost_usd, input_hash)`
  2. `spans (span_id PK, trace_id, workflow_id, node_id, name, model_id, provider, latency_ms, prompt_tokens, completion_tokens, total_tokens, cached_tokens, cost_usd, prompt_hash, status, error_text, output_keys_json, output_bytes)`
  3. `nodes (workflow_id, node_id [PK], framework, kind, model_id, provider, source_file, start_line, end_line, prompt_tokens, prompt_hash, is_validation_gate, pure_computation, tools_json, input_fields_json, output_fields_json, system_prompt)`
  4. `edges (workflow_id, source_node, target_node, edge_kind, fields_json)`
  5. `field_stats (workflow_id, node_id, field_name [PK], dtype, avg_bytes, max_bytes, est_tokens, null_rate, nunique_count, sample_preview)`
- **`HybridSearchIndex` (`search_index.py`)**: Combines TF-IDF cosine similarity + inverted symbol overlap to inject strictly Top-K relevant artifacts instead of full repos.
- **`budget_packer.py` Token-Cutting Primitives**:
  - `pack_field_profiles`: Converts nested objects/arrays into compact statistical signatures (`dtype`, `count`, `null_pct`, `avg_bytes`, `max_bytes`, `avg_tokens`, `nunique`, `sample_preview`) — fixing unbounded nested-dict leaks in handoff & evaluation prompts.
  - `pack_json_diff`: Compares `baseline` vs `optimized` outputs, collapses unchanged fields to `unchanged_key_count` + `identical_decision_keys`, and sends ONLY differing keys within `max_chars=2400` (saving ~70–95% of judge prompt tokens).
  - `dedupe_prompt_group`: Factors shared boilerplate instruction lines (`>= 24` chars appearing in `>= 2` agents) and shared `backstory` values into top-level `shared_instructions` / `shared_backstory`, omits empty optional fields, and replaces already-covered goals/tasks with `[in_prompt]`.
  - `pack_agent_evidence_card`: Summarizes role, prompt excerpt on line boundaries, execution order shapes, and output key types (`< 900`–`1800` chars).
- **`TraceAnalyst` (`trace_analyst.py`)**:
  - **Zero-Token Recipes**: `cost_pareto`, `latency_bottlenecks`, `handoff_bloat`, `error_clusters`, `cache_opportunities`, `retry_loops`.
  - **AST-Whitelisted Sandbox (`validate_ast_safety`)**: Restricts generated Python scripts to `{"pandas", "numpy", "math", "statistics", "json", "collections"}` and safe builtins (`abs`, `all`, `any`, `bool`, `dict`, `enumerate`, `float`, `int`, `isinstance`, `len`, `list`, `max`, `min`, `range`, `round`, `set`, `sorted`, `str`, `sum`, `tuple`, `zip`), binding read-only copies of `df_traces`, `df_spans`, `df_nodes`, `df_edges`, `df_field_stats`.

### 4.3 The 6 Research-Grade Optimization Engines & Cross-Engine Pareto Frontier (`awo/optimizers/*`)
1. **Caching (`caching.py`)**: Detects dynamic slots (`{today}`, `{timestamp}`) breaking prefix KV cache reuse + duplicate canonical prompt clusters across traces.
2. **Model Routing (`model_routing.py`)**: Scores complexity in `[0.05, 0.95]` via regex task markers, tool count, validation gate flag, mean completion tokens, and empirical determinism:
   - `complexity <= 0.42`: Direct light-tier swap (`direct_fast_route`).
   - `0.42 < complexity <= 0.65`: FrugalGPT 2-stage cascade (`frugalgpt_cascade`, assuming ~15% escalation).
   - `complexity > 0.65`: Evaluates balanced medium tier only if baseline is heavy and cost reduction >= 12%.
3. **Parallelization (`parallelization.py`)**: Verifies topological reachability independence, zero def-use data edges, and pure-computation barrier (`pure_computation=True`, no mutating DB/file side effects) + computes CPM Amdahl latency reduction.
4. **Prompt Optimization (`prompt_opt.py`)**: `tiktoken` structural compression & optional OpenRouter GEPA-lite reflection preserving `MUST`/`NEVER`/JSON keys/`{slot}` invariants.
5. **Topology (`topology.py`)**: Eliminates pass-through wrapper hops, compiles deterministic regex/lookup nodes to zero-token code, and performs DP adjacent-chain consolidation while strictly blocking validation-gate merges.
6. **Handoff (`handoff.py`)**: Recursive JSONPath def-use projection pruning unconsumed upstream fields and substituting oversized payloads via `ArtifactStore` pointers.
- **Orchestrator (`orchestrator.py`)**: Detects conflicts (e.g., merging two nodes in topology invalidates single-node routing candidates on those nodes) and extracts Non-Dominated Pareto Frontier candidates (`select_pareto_candidates`).

### 4.4 Target-MAS 5-Dimension Discovery (`Target-MAS-Dataset-main/optimization_agent/`)
- **Dynamic Graph & Model Filtering (`discovery.py`)**:
  - `_norm_agent_id()` strips `"agent:"` prefixes and ignores `_NON_DEPENDENCY_RELS = {"observed_execution_order", "agent_task_assignment", "function_call", "agent_invocation"}` when building transitive reachability.
  - Parallelization orders nodes by observed runtime execution rank before greedily pairing disjoint independent agents sorted by latency savings `min(lat_a, lat_b)`.
  - Model selection excludes `_HIGH_STAKES_TERMS` (`final_review`, `fact_check`, `approval`, `compliance`, `audit`, `deviation`, `legal`, `risk`, `decision`, `judge`, `synthesis`, `strateg`), prioritizes `_ROUTINE_TERMS`, and falls back cleanly on unstructured repos to non-high-stakes agents with `0 < mean_tokens <= 1500`.
- **Dimension B (Consolidation)**: 70% model context window pre/post checks (`token_budget.py`), 50% cumulative token chain segmentation (`segmentation.py`), semantic validation classifier (`validator_classifier.py`), deduplicated unified prompt generation (`prompt_combiner.py`).
- **Dimension D (Model Selection via JEV)**: Hard eligibility filter rejects unhosted/deprecated models & checks context/tools (`eligibility_filter.py`), runs 2-agent JEV LangGraph (`Agent 1` requirements -> `Agent 2` selector on `typesafe/jev-1.14` via OpenRouter first, direct TypeSafe fallback).

### 4.5 Providers, Caching, Codemods, Verification Gate & SHA-256 Ledger
- **`GroqPoolProvider` (`groq_pool.py`, `groq_slots.py`)**: Parses Go-style duration headers (`parse_duration_seconds`), scores slots by remaining RPM/TPM headroom, auto-cools 429/TPD exhausted slots, and fails over cleanly across up to 20 keys.
- **`OpenRouterProvider` (`openrouter.py`)**: Routes with `provider: {"sort": "throughput"}`, wraps static system prompt blocks with `cache_control` when supported, records `usage.cost` & `reasoning_tokens`, fast-fails immediately on HTTP `402` (insufficient credits), and exposes `call_jev(...)` to `typesafe/jev-1.14`.
- **`TwoTierSemanticCache` (`cache.py`)**: SQLite WAL table `llm_cache` supporting Tier-1 SHA-256 exact match (`compute_exact_key`), Tier-2 TF-IDF cosine similarity (`threshold=0.92`), and prefix hash observation (`compute_prefix_hash`).
- **`VerificationGate` (`gate.py`, `equivalence.py`)**:
  - **Tier 0**: Schema / JSON parse parity (`min_tier0_pass_rate = 1.0`).
  - **Tier 1**: ID-safe flattened canonical structural & decision leaf match (`min_tier1_score = 0.80`, **`max_decision_flips = 0`**).
  - **Tier 2**: Semantic TF-IDF cosine (`min_tier2_cosine = 0.75`).
  - **Tier 3**: Optional A/B swap-consistent diff-only OpenRouter LLM judge (`min_tier3_judge_score = 0.75`) + paired bootstrap 95% CIs on latency/cost deltas.
- **`SavingsLedger` (`savings_ledger.py`)**: Appends SQLite rows chaining `entry_hash = SHA256(entry_id, tenant_id, workflow_id, mechanism, model_requested, model_routed, tokens_saved, baseline_cost_usd, optimized_cost_usd, saved_usd, prev_hash, created_at)` and generates 20% gain-share invoices.

---

## 5. API, WebSocket, MCP & CLI Contracts

### 5.1 Enterprise v2.1 API & WebSocket (`Target-MAS-Dataset-main/api/routes/enterprise.py` & `api/main.py`)

| Method & Endpoint | Request / Parameters | Response / Behavior |
| :--- | :--- | :--- |
| `GET /api/v2/health` | — | Service status, active provider, Groq key count, `openrouter_configured`. |
| `GET /api/v2/pool` | — | Masked Groq pool slots (`slot_01..20`), healthy counts, masked OpenRouter key & base URL. |
| `GET /api/v2/activity` | `?limit=50&since_id=0&session_id=&source=` | `{"events": [...]}` from WAL `ActivityLog`. |
| `GET /api/v2/sessions`, `/latest`, `/{id}` | `?limit=30` | Lists / retrieves dynamic `SessionStore` bundles for 2D Pixel Office (`overview`, `baseline`, `review`, `results`, `report_bundle`, `diffs`). |
| `POST /api/v2/sessions/{id}/approve` | `{selected_candidate_ids[], risk_acknowledged_candidate_ids[]}` | Persists HITL approved scope on dynamic session and broadcasts `session_updated`. |
| `DELETE /api/v2/sessions/{id}` | — | Removes dynamic session and emits `session_deleted` WS sync event. |
| `GET /api/v2/skill` | — | `SKILL.md`, resolved `.venv` Python path, MCP JSON configs (`antigravity`, `cursor`, `claude_code`, `windsurf`), MCP tool list. |
| `POST /api/v2/scan` | `{workflow_id?, repo_path? \| source_files?}` | Canonical `WorkflowGraph` JSON + saves dynamic session (`source="drop_ui"`). |
| `POST /api/v2/optimize` | `{workflow_id?, repo_path? \| source_files?, traces_path?, provider?, monthly_run_volume}` | `graph`, `stats`, `plan`, unified `diffs`, `pr_markdown` + saves dynamic session. |
| `POST /api/v2/drop` | `{workflow_id?, repo_path?, traces_path?, source_files?, provider?, monthly_run_volume?, question?}` | Async `AWOOptimizer.optimize_async`: `session_id`, 6 `pipeline_steps`, `detected_files`, `graph`, `index_counts`, `diagnostics`, `question_answer`, `plan`, `diffs`, `pr_markdown`. |
| `POST /api/v2/drop/upload` | Multipart form: `files[]` (incl. `.zip`), `workflow_id?`, `provider?`, `monthly_run_volume?`, `question?` | Extracts & unpacks safely via `extract_uploaded_files`, infers workflow name when omitted, runs `optimize_async`, adds `uploaded_files` manifest. |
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

### 5.3 MCP Server (`awo mcp` / `awo/mcp/server.py` — 8 Tools) & BYO Coding Agent Skill (`skills/awo-optimize/SKILL.md`)

1. `awo_scan_repo(repo_path, workflow_id?, summary_only=True)` — Compact IR avoiding prompt dumps.
2. `awo_analyze_traces(repo_path, traces_path?, workflow_id?, summary_only=True)` — Graph + trace correlation stats.
3. `awo_query_traces(repo_path?, traces_path?, recipe="cost_pareto", question?)` — Data Analyst SQL/Pandas diagnostics without dumping raw traces.
4. `awo_optimize_anything(target_path?, traces_path?, provider?, monthly_run_volume=100000, question?)` — Universal drop-anything entrypoint (`source="mcp_agent"`).
5. `awo_propose_optimizations(repo_path, traces_path?, provider?, monthly_run_volume=100000)` — 6-engine Pareto ROI plan.
6. `awo_generate_codemod_diff(repo_path, codemod_specs_json)` — Lossless LibCST/TS AST unified diffs.
7. `awo_verify_equivalence(workflow_id, candidate_ids_json, samples_json)` — 4-Tier Gate verification (`tier1_decision_flips == 0`).
8. `awo_get_savings_report(tenant_id="default", db_path?, gain_share_pct=20.0)` — Auditable SHA-256 ledger + gain-share invoice.

### 5.4 CLI Commands (`awo/cli.py` — `awo ...`)

`scan` | `analyze` | `optimize` | `drop` | `query` | `proxy` | `savings` | `mcp`

---

## 6. Configuration, Environment Variables & Security Controls

| Env Variable | Scope & Default / Purpose |
| :--- | :--- |
| `LLM_PROVIDER` / `OPTIMIZER_LLM_PROVIDER` | Active platform provider (`openrouter` in `.env`, `groq` fallback when `AWO_SKIP_DOTENV=1`). |
| `OPENROUTER_API_KEY` | Optimizer / evaluator / JEV OpenRouter credential (strictly masked & scrubbed). |
| `OPENROUTER_BASE_URL` | Defaults to `https://openrouter.ai/api/v1`. |
| `DEFAULT_OPENROUTER_MODEL` / `OPENROUTER_REASONING_MODEL` | Reasoning tier (`openai/gpt-oss-120b`). |
| `OPENROUTER_FAST_MODEL` | Fast cheap tier (`openai/gpt-oss-20b`). |
| `OPENROUTER_AUTOFIX_MODEL` | Autofix / JSON repair tier (`openai/gpt-4.1-mini`). |
| `OPENROUTER_JEV_URL` / `OPENROUTER_JEV_MODEL` | `https://openrouter.ai/api/v1/systemone` / `typesafe/jev-1.14`. |
| `TYPESAFE_API_KEY` | Optional direct TypeSafe JEV fallback key. |
| `GROQ_API_KEY_1..20` / `GROQ_BASE_URL` | Strictly for Target-MAS dataset execution & Groq Pool tests (`https://api.groq.com/openai/v1`). |
| `AWO_STORAGE_DIR` / `AWO_SQLITE_DB_PATH` | SQLite storage directory (default `<repo_root>/.awo_data/awo.sqlite3`; `/tmp/awo_data` on Render Free Tier). |
| `AWO_API_KEY` | Optional API key enforced (`X-AWO-API-Key`, `Authorization: Bearer`, `?api_key=`) on `/api/v2/*`, `/mcp`, and `/ws/enterprise`. `/health` stays open for keep-alive cron jobs. |
| `AWO_PUBLIC_URL` / `AWO_CORS_ORIGINS` / `AWO_ALLOW_RENDER_CORS` | Hosted public base URL, extra CORS origins, and `*.onrender.com` CORS toggle (`RENDER` env enables automatically). |
| `AWO_CACHE_ENABLED` / `AWO_CACHE_TTL_SECONDS` / `AWO_SEMANTIC_CACHE_THRESHOLD` | SQLite semantic cache toggles (`true`, `86400`, `0.92`). |
| `AWO_SKIP_DOTENV` / `AWO_ACTIVITY_DISABLE` | Test isolation flags (`1` disables reading local `.env` or writing activity telemetry). |

**Security Controls**:
- `scrub_secrets()` (`awo/config.py`) redacts `gsk_*`, `sk-or-v1-*`, `sk-*`, `ghp_*`, and `Bearer ...` tokens before storing events or raising HTTP errors (`EventService` + `ActivityLog`).
- `_resolve_safe_workspace_path()` rejects parent traversal (`..`) and out-of-root absolute paths with HTTP `400`.
- `_extract_zip_safely()` and `extract_uploaded_files()` block zip-slip paths, binary NUL payloads, and oversized archives (> 500 files / 25 MB).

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

---

## 8. Execution, Demo & Verification Playbook

Run all commands from workspace root (`c:\Users\Chait\Downloads\Desktop\Agentic-Workflow-Optimizer-Final`) in Windows PowerShell 5.1:

```powershell
# 1. Launch Visual Workplace (FastAPI :8000 + Vite React UI :5173 -> open "Enterprise AWO v2" tab)
.\run_workplace.bat

# 2. Drop Anything via CLI (repo dir, .zip, notebook, prompts, or raw traces)
.\.venv\Scripts\python.exe -m awo drop .\any-target-repo --traces .\traces.jsonl --diff
.\.venv\Scripts\python.exe -m awo query .\traces.jsonl --recipe cost_pareto

# 3. Start Standalone Proxy or MCP Server
.\.venv\Scripts\python.exe -m awo proxy --host 127.0.0.1 --port 8100
.\.venv\Scripts\python.exe -m awo mcp

# 4. Run AST Size (<= 350 lines in awo/) & Unused-Import Audit + tests_awo (32 tests)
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
