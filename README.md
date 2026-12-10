# Agentic Workflow Optimizer (AWO v2.1)

Framework-agnostic, structure-free AI workflow optimization platform, OpenAI-compatible AI cost gateway, indexed SQL/Pandas Trace Data Analyst, and polyglot code optimizer.

## Architecture Overview

```text
.
├── awo/                        # Core framework-agnostic optimization platform (v2.1)
│   ├── analyst/                # Sandboxed Python Trace Data Analyst (zero-token recipes + SQL/Pandas queries)
│   ├── billing/                # Tamper-evident SHA-256 SQLite SavingsLedger & gain-share billing
│   ├── codemods/               # Lossless LibCST Python & TypeScript codemods
│   ├── engine/                 # Async DAG runtime, HITL checkpoints, and EventBus
│   ├── evaluation/             # Tier 0-3 statistical equivalence gate, diff-only judge & Pareto frontier
│   ├── gateway/                # Drop-in OpenAI-compatible proxy (`/v1/chat/completions`)
│   ├── indexing/               # SQLite trace/field stats index, hybrid search & dynamic budget packer
│   ├── ingestion/              # Drop-anything Python/TS/Prompt scanner + OTel/Proxy/CSV/JSONL trace collector
│   ├── integrations/           # GitHub App PR linter & automated PR patch generator
│   ├── ir/                     # Canonical WorkflowGraph, ExecutionTrace & OptimizationPlan IR
│   ├── mcp/                    # Stdio MCP server (progressive disclosure, `awo_query_traces`, `awo_optimize_anything`)
│   ├── optimizers/             # 6-engine suite (caching, routing, parallel, prompt, topology, handoff)
│   ├── providers/              # Tiered OpenRouter optimizer provider (+ JEV `typesafe/jev-1.14`) & Groq pool for target replay
│   ├── sandbox/                # Isolated code sandbox & async shadow replay runner
│   ├── cli.py                  # Unified CLI (`awo scan | analyze | optimize | drop | query | proxy | savings | mcp`)
│   ├── config.py               # Environment settings & secret masking/scrubbing
│   └── drop_in.py              # `AWOOptimizer` / `optimize_anything()` zero-layout entrypoint
├── tests_awo/                  # Unit & integration tests for AWO v2.1
├── deploy/                     # Containerfile (`Dockerfile`) and `docker-compose.yml`
├── skills/awo-optimize/        # Reusable coding-agent skill specification
├── Target-MAS-Dataset-main/    # Reference MAS workplace app, FastAPI API, React UI, and benchmark workflows
├── Ingestion_Traces_final/     # Reference trace fixtures
├── JEV_testing/                # Reference workflow evaluation fixtures
└── run_workplace.bat           # Windows launcher for FastAPI Backend (8000) & Vite UI (5173)
```

## Provider Isolation (`OpenRouter` vs `Groq`)

- **Optimizer & Evaluators (`awo/` & `optimization_agent/`):** Uses OpenRouter (`LLM_PROVIDER=openrouter`, `OPTIMIZER_LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`) with tiered model routing (`typesafe/jev-1.14` fast-pass → `openai/gpt-oss-20b` fast/analyst tier → `openai/gpt-oss-120b` prompt consolidation/rewriting tier), SQLite response caching, and HTTP `402` fast-fail.
- **Target Dataset Agents (`Target-MAS-Dataset-main/Agents/` & replay sandbox):** Remain 100% isolated on Groq (`GROQ_API_KEY_1..20`) so benchmark comparisons are strictly preserved.

## Quick Start

### 1. Configure Environment

Copy `.env.example` to `.env` and populate your OpenRouter and Groq credentials:

```powershell
Copy-Item .env.example .env
```

### 2. CLI Commands

Run with the project virtualenv (`.venv\Scripts\python.exe`):

```powershell
# Drop any file, codebase, prompt config, or raw CSV/JSONL/OTel traces
.venv\Scripts\python.exe -m awo.cli drop <path_or_trace_dir> --diff

# Run zero-raw-trace SQL/Pandas Data-Analyst recipes or questions on indexed traces
.venv\Scripts\python.exe -m awo.cli query <repo_or_traces_path> --traces <traces_path> --recipe cost_pareto

# Scan Python/TypeScript/Prompt artifacts into canonical WorkflowGraph IR
.venv\Scripts\python.exe -m awo.cli scan <repo_or_file_path>

# Correlate static IR with runtime traces
.venv\Scripts\python.exe -m awo.cli analyze <repo_or_file_path> --traces <traces_path>

# Generate ranked optimization candidates (+ lossless unified diffs)
.venv\Scripts\python.exe -m awo.cli optimize <repo_or_file_path> --diff

# Start the OpenAI-compatible optimization proxy (127.0.0.1:8100)
.venv\Scripts\python.exe -m awo.cli proxy --host 127.0.0.1 --port 8100

# Inspect verified SHA-256 savings & gain-share invoice
.venv\Scripts\python.exe -m awo.cli savings --tenant default

# Run the MCP stdio server
.venv\Scripts\python.exe -m awo.cli mcp
```

### 3. Agentic Workplace UI & API

Start both the FastAPI backend (`http://127.0.0.1:8000`) and Vite frontend (`http://127.0.0.1:5173/`):

```powershell
.\run_workplace.bat
```

FastAPI mounts `/api/v2/*` enterprise routes including `/api/v2/drop` and `/api/v2/query`.

## Verification

```powershell
# AWO v2.1 platform tests
.\.venv\Scripts\python.exe -m pytest tests_awo -v

# Reference dataset & workplace backend tests
Set-Location Target-MAS-Dataset-main
..\.venv\Scripts\python.exe -m pytest tests -m "not smoke" -v

# Frontend type-check, unit tests, and production bundle
Set-Location frontend
npx tsc --noEmit
npm test -- --run
npm run build
```
