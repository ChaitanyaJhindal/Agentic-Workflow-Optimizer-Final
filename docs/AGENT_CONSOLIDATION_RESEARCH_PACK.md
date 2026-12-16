# Agent Consolidation & Topology Fusion — Research Pack & Architectural Specification (AWO v2.1.1)

**Engine:** Engine 5 — Flag-Free, Mathematically Idempotent Agent Consolidation (`Arch 5`)
**Core Modules:** `awo/optimizers/consolidation_models.py`, `awo/optimizers/consolidation_barriers.py`, `awo/optimizers/consolidation_combiner.py`, `awo/optimizers/consolidation_dp.py`, `awo/optimizers/topology.py`

---

## 1. Audit of Legacy Consolidation Implementations

| Implementation | Root Cause of Non-Idempotency (`f(f(G)) != f(G)`) | Additional Gaps |
| :--- | :--- | :--- |
| **Previous `awo/optimizers/topology.py`** | **Bug 1 (Window-Cap Cascade):** Inner DP loop bounded slice width `for i in range(max(0, j - 3), j - 1)`. On a 4-node chain `[a, b, c, d]`, Pass 1 fused `[a, b, c]` into `M_abc`, leaving `[M_abc, d]`. Pass 2 saw 2 adjacent nodes and fused `M_abc + d`! Also evaluated raw prompt sums rather than post-dedup prompt size. | Blocked any node with `len(tools) > 0` even for pure read-only tools; ignored heterogeneous model-tier pricing asymmetries (`nano -> 120B` loss). |
| **Legacy `Target-MAS-Dataset-main/optimization_agent/consolidation/segmentation.py`** | **Bug 2 (Post-Dedup Compression Cascade):** Used a `50%` cumulative baseline budget heuristic (`total_tokens * 0.50`) and evaluated raw prompt token sums during Pass 1 DP segmentation, while `dedupe_prompt_group()` shrank overlapping boilerplate only *after* merging. On Pass 2, the smaller deduped prompt fit under the window and triggered a second cascade merge. | Hardcoded workflow-specific assumptions (`Target-MAS-Dataset-main`), preserved intact per Decision 5A for legacy 229-test benchmark stability. |

---

## 2. Research Foundations (2024–2026 Academic Literature & Industry Consensus)

1. **AgentMerge (Kang et al., Dec 2026, `arXiv:2612.22073`)**: Demonstrates adjacent role merging via composite prompts achieves **47.1%–56.1%** token reduction while outperforming post-pruning accuracy by preserving task instructions within fused boundaries.
2. **Towards a Science of Scaling Agent Systems (Google Research, `arXiv:2512.08296`)**: Evaluates multi-agent configurations, quantifying:
   - **-39% to -70% sequential coordination penalty** when dependent linear reasoning steps are unnecessarily split across separate LLM turns.
   - **Tool-coordination tax** sharply degrading accuracy as per-agent tool fan-out grows (`16+` tools).
   - **Error amplification**: **17.2×** unverified independent fan-out vs. **4.4×** with centralized validation bottlenecks — establishing why validation gates must remain hard fusion barriers.
3. **Why Do Multi-Agent LLM Systems Fail? — MAST (Cemri et al., NeurIPS 2025)**: Analyzes 1,600+ runs across 7 frameworks (`41%–86.7%` failure rates), pinpointing inter-agent handoff drift, context overload, and missing verification boundaries.
4. **FlowCompile (`arXiv:2605.13647`, May 2026)**: Applies compiler **Single-Entry Single-Exit (SESE) operator fusion** and purity/side-effect barriers to LLM workflows.
5. **MASS (Zhou et al., ICLR 2026, `arXiv:2502.02533`)**: Joint optimization of block-level prompts, topology, and workflow-level instructions; validates preserving invariants before committing composite prompts.
6. **Graph & Topology Search / Pruning Family**: *AgentPrune* (Zhang et al., 2025), *AgentDropout* (2025), *SafeSieve* (`arXiv:2508.11733`, 0-extension clustering + complementarity), *MessageSieve* (EMNLP 2026), *AgentSlimming* (May 2026), *AFlow* (ICLR 2025), *MaAS*, *ScoreFlow*, *FlowMAS*, *G-Designer*.
7. **Industry Architectural Consensus**:
   - **Cognition (*"Don't Build Multi-Agents"*)**: Consolidate dependent sequential work so action/context traces stay coherent inside one inference pass.
   - **Anthropic (*"Building Effective Agents"*)**: Split *only* for genuinely parallel read-heavy branches (`parallelization`) or independent verification gates; fuse sequential bottlenecks.

---

## 3. Architecture Evaluation Matrix & Layer Assignment

| Candidate Architecture | Flag-Free Idempotency | Accuracy Safety | Token & Latency Win | Cold-Start Ready | Compute Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arch 1 — Greedy Pairwise Merge** | Fails (cascades on length >= 3) | Moderate | Moderate | Yes | Very Low |
| **Arch 2 — Fixed Window DP (`k <= 3`)** | Fails on chains `>= 4` | Moderate | Partial | Yes | Low |
| **Arch 3 — Pure LLM Topology Rewriter** | Non-deterministic | Low risk of drift | Variable | Yes | High |
| **Arch 4 — Learned GNN / SafeSieve** | Depends on weights | Requires training data | High | No (needs dataset) | Medium-High |
| **Arch 5 — Exact Global Bellman DP + Intrinsic Invariants + 4-Tier Gate (Selected)** | **Mathematically Guaranteed (`f(f(G)) = f(G)`)** | **0 Decision Flips (Gate-enforced)** | **Optimal over all `[i..j]`** | **Yes (Zero training needed)** | **0 LLM Tokens Default** |

### Exact Layer Assignment
- **SESE Barrier & Linear Chain Decomposition (`consolidation_barriers.py`)**: 100% deterministic graph analysis (Tarjan SCCs from `parallel_graph.py`, degree checks, 3-state purity, HITL & validation-gate detection), plus optional JEV (`typesafe/jev-1.14`) gate confirmation when `use_jev_boundaries=True`.
- **Feasibility & Exact Bellman DP (`consolidation_dp.py`)**: 100% deterministic exact partitioning over all contiguous slices `[i..j]` (`0 <= i < j <= n`) with zero artificial window cap.
- **Composite Prompt Synthesis (`consolidation_combiner.py`)**: Default associative deterministic clause union (`polish_with_llm=False`) with optional `temperature=0.0` invariant-verified LLM polish + bounded closure (`max_closure_rounds=3`).
- **Counterfactual Safety Gate (`verify_consolidation_counterfactually`)**: 4-Tier Behavioral Equivalence Gate enforcing `0` Tier-1 decision flips.

---

## 4. Mathematical Proof of Flag-Free Idempotency ($f(f(G)) = f(G)$)

Given a maximal barrier-free linear chain $C = [v_1, v_2, \dots, v_n]$, let every node $v$ be mapped to intrinsic merge-invariant descriptors:
1. **Canonical Clauses** $\mathcal{K}(S) = \bigcup_{v \in S} \mathcal{K}(v)$ (newline-then-sentence split with case-insensitive deduplication; joining with `\n` recovers the exact same clause set $\mathcal{K}(\text{materialize}(S)) = \mathcal{K}(S)$).
2. **Effective Tokens**:
   - $P_{\text{eff}}(S) = \text{tok}(\mathcal{K}(S)) + D_{\text{dyn}}(v_{\text{head}(S)})$, where $D_{\text{dyn}}$ captures entry dynamic input tokens only.
   - $C_{\text{eff}}(S) = C_{\text{tail}(S)} + 18 \cdot |O_{\text{ext}}(S) \setminus O_{\text{tail}}(S)|$.
   When materialized as node $M_S$, Pass 2 computes identical $P_{\text{eff}}(M_S) = P_{\text{eff}}(S)$ and $C_{\text{eff}}(M_S) = C_{\text{eff}}(S)$.
3. **Unique Tools** $T(S) = \bigcup_{v \in S} T(v)$ and **Cognitive Objectives** $\Omega(S) = f_{\text{obj}}(\mathcal{K}(S))$ satisfy strict set associativity ($X(S_1 \cup S_2) = X(S_1) \cup X(S_2)$).
4. **Dominant Model Tier** $M^*(S) = \max_{v \in S}(\text{tier}(v), \text{price}(v), \text{id}(v))$ is a strict associative max operator.

Therefore, Pass 1's global Bellman DP chooses partition $(S_1, \dots, S_m)$ minimizing total objective $\sum_{r=1}^m J(S_r)$ with deterministic tie-breaking `(total_J, segment_count, split_tuple)` across **all** $0 \le i < j \le n$. On Pass 2 (with zero metadata flags and anonymized node IDs `anon_0, anon_1, ...`):
- For every contiguous union of multiple Pass-1 output nodes $U = M_a \cup \dots \cup M_b$ ($b > a$), Pass 1 already evaluated the exact corresponding span $S_a \cup \dots \cup S_b$ under identical $\Phi(U) = \Phi(S_a \cup \dots \cup S_b)$ and $J(U) = J(S_a \cup \dots \cup S_b)$.
- Either $\Phi(U) = \text{False}$ or $J(U) \ge \sum_{r=a}^b J(S_r)$ (strict optimality of Pass 1's global DP).
- With deterministic tuple tie-breaking preferring minimal segment count only on strict equality already resolved in Pass 1, no multi-node union $U$ improves `(total_J, segment_count, splits)`. Hence Pass 2 selects every singleton $[M_r]$, emits **0 candidates**, and returns `status == "already_optimal"`. Q.E.D.

---

## 5. Approved Architecture Decision Records (ADRs)

- **1A — Intrinsic Safety Ceilings**: `max_context_fraction = 0.60`, `abs_context_token_cap = 16000`, `max_unique_tools = 8`, `max_external_output_fields = 16`, `max_cognitive_objectives = 8`.
- **2A — Heterogeneous Model-Tier Fusion**: Upgrade fused segments to capability-dominant $M^*(S)$ and gate out merges whose exact catalog-priced cost exceeds split singleton cost.
- **3A — Deterministic Associative Clause-Union Default**: Zero LLM cost, exact 1-pass fixed point by default; opt-in `polish_with_llm=True` runs bounded closure (`max_closure_rounds = 3`) with invariant verification.
- **4A — Advisory `consolidate_nodes` Specs in Codemods**: LibCST/TS preserves source syntax safely while supplying structured composite specs for MCP sandboxed execution.
- **5A — Clean Separation from Legacy Benchmark**: `Target-MAS-Dataset-main/optimization_agent/consolidation/*` and benchmark reports remain untouched.
