# AWO Parallelization Research & Engineering Pack (Engine 3 — Arch 6)

> **Purpose:** Authoritative compiler, distributed-systems, and agentic-serving research foundation behind AWO v2.1.1 Engine 3 (`awo/optimizers/parallelization.py`, `parallel_graph.py`, `parallel_cpm.py`, `parallel_intra.py`, `parallel_speculative.py`, `awo/ingestion/parallel_forensics.py`, and `awo/mcp/parallel_directives.py`).  
> **Architecture:** **Arch 6 — Multi-Layer Hybrid Compiler + Trace/CPM + Optional Bounded JEV/LLM + Empirical 4-Tier Gate**.

---

## 1. Theoretical & Research Foundations

### Pillar 1 — Classical Compiler, Graph & Scheduling Theory
1. **Bernstein's Conditions (A. J. Bernstein, *IEEE Trans. Electron. Comput.*, 1966)**
   - Two tasks $T_i, T_j$ preserve sequential semantics under concurrent execution iff their input sets ($I$) and write sets ($O$) satisfy all three non-interference conditions:
     - **RAW (Read-After-Write / Flow Dependency):** $O_i \cap I_j = \emptyset$ and $O_j \cap I_i = \emptyset$
     - **WAR (Write-After-Read / Anti-Dependency):** $I_i \cap O_j = \emptyset$ and $I_j \cap O_i = \emptyset$
     - **WAW (Write-After-Write / Output Dependency):** $O_i \cap O_j = \emptyset$
   - **AWO Rule:** Distinguish *local returned dict keys* (`output_fields` in pure functions -> RAW only) from *shared mutable state writes* (`GraphState` / `write_fields` / AST `state[k]=` / `self.*` mutations -> WAR & WAW unless protected by explicit commutative reducers).
2. **Tarjan's Strongly Connected Components (Robert Tarjan, *SIAM J. Comput.*, 1972)**
   - Finds all maximal strongly connected components (SCCs) in linear time $O(V + E)$.
   - **AWO Rule:** Replace unweighted Kahn's sort (which silently drops cyclic nodes and everything downstream) with Tarjan SCC condensation + back-edge isolation inside cyclic SCCs (`conditional=True` retry back-edges), keeping both intra-loop branches and post-loop DAG stages analyzable.
3. **Critical Path Method (CPM), Amdahl's Law & Graham's List Scheduling (R. L. Graham, 1966 / 1969)**
   - Graham proved $(2 - 1/m)$ makespan bounds for greedy list scheduling over dependency DAGs, governed by the workflow's longest path (CPM).
   - **AWO Rule:** Never score parallel speedup against $\sum_{v \in V} L_v$ (sum of all nodes), which approves off-critical-path branches that yield $0\text{ ms}$ wall-clock improvement. Compute true makespan delta $\Delta_{\text{CPM}} = \text{CPM}(E_{\text{base}}) - \text{CPM}(E_{\text{proj}})$ and enforce $\Delta_{\text{CPM}} / \text{CPM}(E_{\text{base}}) \ge 5.0\%$ while bounding worker concurrency ($C_{\max} = 5$, soft ceiling $8$) to prevent tail starvation.

### Pillar 2 — Compiler-Style & Typed-IR Agent Orchestration
4. **LLMCompiler — Kim et al. (UC Berkeley, ICSI, LBNL), *ICML 2024*, `arXiv:2312.04511`**
   - Introduces a Function Calling Planner, Task Fetching Unit, and Executor dispatching dependency-ready tool calls concurrently instead of sequential ReAct loops. Reported up to **3.7x** latency speedup, **6.7x** cost savings, **~9%** accuracy improvement over ReAct, and **1.35x** speedup over native parallel function calling.
   - **AWO Rule:** Separate dependency resolution from prompt-text prose and treat dynamic fan-out/join boundaries as explicit first-class IR waves.
5. **EvoC2F — Wei et al., *"EvoC2F: Compiling Tool Orchestration for Efficient and Evolvable LLM Agents"*, *ICML 2026*, *PMLR Vol. 306*, pp. 133855–133884**
   - Constrains planning to a typed Plan IR carrying semantic annotations for side effects and resource dependencies ($E_{\text{data}}$ vs. resource conflicts), gated by verification-based evolution. Reported **63%–71%** latency reductions with **<1%** regression.
   - **AWO Rule:** Never emit unverified parallel transforms on unanalyzed external calls; bind 3-state purity (`verified_pure`, `known_impure`, `unknown_opaque`) and mandatory 4-Tier Gate proof (`requires_shadow_validation=True`) for non-proven operations.
6. **Plan-over-Graph — Zhang, Ma, Cao, Zhang, & Zhao (2025), `arXiv:2502.14563`**
   - Converts complex sequential natural-language plans into explicit abstract task DAGs for global parallel scheduling.
   - **AWO Rule:** Do not mistake trace ordering (`observed_execution_order`) or unconditional static wiring (`control_flow` with `conditional=False` and disjoint inspected I/O) for hard data edges.

### Pillar 3 — Imperative Python & Loop Parallelism
7. **$\lambda_O$ Opportunistically Parallel Lambda Calculus & Opal — Mell, Kallas, Zdancewic, & Bastani, *OOPSLA 2025* (PACMPL), and PopPy — Mell et al. (UPenn, CMU, UCLA), *"PopPy: Opportunistically Exploiting Parallelism in Python Agentic Workflows"*, `arXiv:2605.18697`**
   - Demonstrates confluent opportunistic dispatch of independent external/impure calls in Python compound AI programs using ahead-of-time def-use analysis, variable promotion, and conservative effect discipline while preserving sequential semantics, delivering up to **6.7x** (typically **~6.4x–6.7x**) speedups.
   - **AWO Rule:** Look *inside* monolithic orchestrator functions for iteration-independent `sequential_for_loop` patterns and `adjacent_independent_io` calls that single-node graph extractors miss.

### Pillar 4 — Sub-Node Primitives & Program-Aware Serving Schedulers
8. **Teola — Tan et al., *ASPLOS 2025*, `arXiv:2407.00326`**
   - Decomposes coarse LLM workflow modules into primitive-level dataflow graphs (retrieval, embedding, tool invocation, prefill, decode), unlocking up to **2.09x** speedup.
   - **AWO Rule:** Treat a single-agent node (e.g., an ERP copilot orchestrator) as a decomposable unit for retrieval/LLM/I/O overlap and post-response offload.
9. **Autellix — Luo et al. (UC Berkeley, Google DeepMind, Shanghai Jiao Tong), `arXiv:2502.13965`**
   - Models multi-call LLM agents as general programs and applies program-context-aware scheduling to eliminate head-of-line blocking, delivering **4–15x** throughput improvement at matched latency vs. vLLM.
10. **Parrot — Lin et al., *OSDI 2024* & Justitia (`arXiv:2510.17015`)**
    - Expose pipeline data-flow abstractions (*Semantic Variables*, Parrot) and fair memory-aware multi-tenant task scheduling (*Justitia*) to prevent resource contention across concurrent agent branches.
    - **AWO Rule:** Enforce explicit concurrency semaphores (`max_concurrency=5`) and flag nested `ThreadPoolExecutor` / `ProcessPoolExecutor` explosions inside `async def` scopes.

### Pillar 5 — Lossless Speculative Execution & Tool–LLM Overlap
11. **Speculative Actions — Ye et al. (Columbia University), *ICLR 2026*, `arXiv:2510.04371`**
    - Runs a fast Speculator alongside an authoritative slow Actor, committing speculative work only when outputs match; achieved up to **55%** next-action prediction accuracy and **~20%** end-to-end latency reduction.
12. **PASTE — Sui et al. (Microsoft Research & SJTU), `arXiv:2603.18897` & B-PASTE — Song, `arXiv:2604.16469`**
    - *PASTE* exploits empirical workflow transition patterns (**55.4%** observed recurring sequence predictability) to run tools speculatively while an LLM is generating, reducing completion time by **43.5%–48.5%** on average and improving tool latency **1.8x**; *B-PASTE* uses bounded branch beams ranked by expected critical-path reduction under tight resource limits.
    - **AWO Rule:** On strictly sequential spines (`gate -> target`), allow speculative overlap **ONLY** when:
      1. `target` is **`verified_pure`** (read-only, zero `write_fields`, never `known_impure` or `unknown_opaque`),
      2. Empirical gate observations satisfy **`N >= 5`** and pass probability **`p_hit >= 0.75`**,
      3. Expected critical-path gain $\Delta L_{\text{spec}} = p_{\text{hit}} \cdot \min(L_{\text{gate}}, L_{\text{target}})$ clears **$\ge 5.0\%$** CPM reduction, and
      4. Discard spend $\text{extra\_1k} = (1 - p_{\text{hit}}) \cdot (C_{\text{target}} \cdot 1000)$ is reported explicitly as negative USD savings (`estimated_savings_usd_per_1k_runs < 0`) isolated strictly to the **Pareto frontier** (never subtracted from cost-first monthly ROI).

### Pillar 6 — Production Systems Engineering Guardrails
- **LangGraph Pregel & `Annotated[..., reducer]`:** Parallel superstep writes to unreduced shared keys raise `InvalidUpdateError`; commutative reducers (`operator.add`, `add_messages`) legally resolve WAW conflicts.
- **Structured Concurrency vs. Nested Pools:** Python `asyncio.gather` / `asyncio.TaskGroup` with `asyncio.Semaphore(5)` avoids GIL saturation and thread explosions from nested executors.
- **Post-Response Background Offload:** FastAPI `BackgroundTasks` / `asyncio.create_task` moves trailing blocking logging/metrics/audit calls off the hot critical path.
- **Rate-Limit Amplification & KV Cold-Start Contention:** Simultaneous $K$-way fan-out amplifies upstream RPM/TPM 429 pressure and defeats KV prefix cache sharing if all calls fire concurrently before call #1 populates the static prefix cache. Escalate risk to `"medium"` and emit prefix-warmup / semaphore-stagger guidance whenever `fan_out >= 5` and static prefix tokens $\ge 1024$.

---

## 2. Architecture Selection Summary (Why Arch 6)

| Architecture Pattern | Graph Recall | Race Safety | Cycles & `control_flow` | Intra-Node | Trace Overlap & CPM | Cost & Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Static Acyclic (Old Engine 3) | Low | Weak (`pure=True` default) | Drops cyclic SCCs silently | None | Uses `sum(all)`, misses overlap | `requires_shadow_validation=False` |
| **Arch 6 (4-Layer Hybrid Compiler + Trace/CPM + Bounded JEV + 4-Tier Gate)** | **Full** | **Bernstein + 3-State Purity** | **Tarjan SCC + Safe `control_flow` Relaxation** | **PopPy / Teola 4-Detector Suite** | **Timestamp Overlap + True $\Delta_{\text{CPM}}$ + Speculative EV** | **Pareto Speculative + Forced 4-Tier Gate** |

---

## 3. Layer Responsibilities & Safety Invariants

1. **Layer 1 (`100%` Deterministic Compiler/Graph — `awo/optimizers/parallel_graph.py`, `awo/ingestion/parallel_forensics.py`):** Tarjan SCC condensation, cycle back-edge peeling, safe unconditional `control_flow` relaxation (with join-preserving bypass contraction), scoped shared-state Bernstein `RAW`/`WAR`/`WAW` + reducer checks, 3-state purity, and intra-node AST detectors.
2. **Layer 2 (`100%` Deterministic Trace/CPM Math — `awo/optimizers/parallel_cpm.py`, `awo/optimizers/parallel_speculative.py`, `awo/ingestion/timestamp_utils.py`):** Wall-clock timestamp overlap suppression (`>= 0.50`), baseline-vs-projected CPM delta (`>= 5.0%`), lossless read-only speculative math (`p_hit >= 0.75`, `N >= 5`), and rate-limit / KV cold-start escalation.
3. **Layer 3 (Optional Bounded JEV/LLM — `parallel_speculative.py` + `analyze_parallelization_async`):** Auto-enabled only when a configured `GeminiProvider` / `OpenRouterProvider` is supplied (`<= 2,400`-char `budget_packer` card, `temperature=0.0`, 100% deterministic offline fallback, native `async` inside FastAPI ASGI + `run_coro_safely()` sync bridge). **Hard invariant:** Layer 3 can add warnings or resolve ambiguity notes, **but can NEVER stamp `verified_pure` or clear `requires_shadow_validation=True`.**
4. **Layer 4 (Empirical 4-Tier Behavioral Equivalence Gate):** Required whenever any target is `unknown_opaque`, intra-node code changes are proposed, unconditional `control_flow` edges with partial I/O were relaxed, nodes sit inside cyclic SCCs, or speculative overlap is proposed (`requires_shadow_validation=True`, zero decision flips allowed).
