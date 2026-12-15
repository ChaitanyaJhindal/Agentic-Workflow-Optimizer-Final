# AWO Sprint 2 Optimizer Upgrades & Statistical Gate Research Pack

> **Scope:** Research-backed upgrades across Engines **1, 4, 5, 6, 7** and AWO's **Verification Gate** (`v2.1.3`), preserving zero-framework core dependencies (`math` stdlib + `numpy` + `scikit-learn` + `pydantic`).

---

## 1. Engine 1 — vCache Adaptive Semantic Threshold Sweep (`awo/optimizers/caching.py`)
- **Research Basis:** *vCache* (*Schroeder et al., MLSys 2025*) — fixed semantic cache similarity thresholds (e.g. `0.88` or `0.92`) either waste valid cache hits when prompts are stable or leak false hits when small semantic variations invert decisions.
- **AWO Implementation (`calibrate_vcache_threshold`):**
  1. Sweeps $\tau \in \{0.80, 0.84, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99\}$ causally ($j < i$) requiring identical entity/numeric/negation signatures (`_entity_signature`).
  2. When ground-truth trace outputs exist, audits every candidate semantic hit against `compute_tier1_equivalence` (`decision_flips == 0`, `score >= 0.80`) and `compute_tier2_cosine >= 0.75`.
  3. Certifies the lowest zero-false-hit $\tau^*$ achieving exact Clopper-Pearson upper error bound $\le \alpha_{\text{err}}$ (default `5%`); otherwise drops cleanly to **exact-only caching** (`tau = 1.0`) whenever every semantic threshold incurs a false hit.

## 2. Engine 4 — Trace-Guided GEPA Pareto Prompt Evolution (`awo/optimizers/prompt_gepa.py`, `prompt_opt.py`)
- **Research Basis:** *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning* (*Agrawal et al., 2025*).
- **AWO Implementation (`run_gepa_evolution`):**
  1. Zero-LLM-token runtime failure mining (`extract_trace_reflection_signals`) extracts error rates, retries, JSON parse failures, and verbose completion spikes into a compact `<= 1,400`-char `feedback_card`.
  2. Evolves variants across structural compression, deterministic schema compaction (`mutate_schema_compact`), failure-guard mutation (`mutate_failure_guard`), optional 3-arg trace-guided LLM reflection, and Pareto crossover (`crossover_pareto_variants`) over a 2D non-dominated `(eval_score, tokens)` pool bounded by `max_generations=3` and strict `{slot}`/constraint/JSON-indentation invariant gates.

## 3. Engine 5 — AgentPrune Spatio-Temporal Pruning (`awo/optimizers/agent_prune.py`, `topology.py`)
- **Research Basis:** *AgentPrune / GPTSwarm* (*Zhang et al., 2024–2025*) — cutting communication graphs both spatially (redundant inter-agent edges) and temporally (redundant late debate/refinement rounds) preserves accuracy while slashing quadratic token blowup.
- **AWO Implementation (`analyze_agent_prune`):**
  - **Spatial Edge Pruning:** Drops non-conditional edges from non-validator sources targeting multi-input join nodes (`in_degree >= 2`) whenever either (a) a multi-hop transitive path already supplies `fields_consumed`, or (b) `>= 4` co-occurring traces show `< 3%` structural information transfer (`zero_info_broadcast`).
  - **Temporal Round Pruning:** Finds the earliest converged round $R^* < R_{\max}$ across multi-round node traces where consecutive outputs keep `cosine >= 0.96` and `0` decision flips.

## 4. Engine 6 — Recursive Nested JSONPath Def-Use Projection (`awo/optimizers/handoff_jsonpath.py`, `handoff.py`)
- **AWO Implementation (`find_nested_prunable_paths`, `project_payload_by_jsonpaths`):** Extends top-level field projection recursively into nested dictionaries and `[*]` array objects (`$.invoice.raw_pdf_pages`, `$.invoice.items[*].debug_blob`) whenever `>= 256` bytes of unreferenced nested paths coexist with referenced sibling paths under the same retained root key, preventing double-counting with `handoff_artifact_<prod>` in `OptimizationOrchestrator`.

## 5. Engine 7 — Data-Driven Optimal History Window $W^*$ (`awo/optimizers/context_window.py`, `context_lenses_b.py`)
- **Research Basis:** JetBrains *"The Complexity Trap"* (2025) & empirical lookback-decay measurements across multi-turn trajectories.
- **AWO Implementation (`compute_optimal_history_window`):** Measures exact lookback lag $\Delta = k - j$ from turns introducing non-user identifiers to later tool calls/outputs, computes an empirical `window_curve` over $w \in [1..8]$, and selects the smallest $W^*$ achieving $\ge 95\%$ empirical lookback recall instead of hardcoding `W=2`.

## 6. Statistical Verification Gate — Exact Clopper-Pearson & Clustered Bootstrap (`awo/evaluation/equivalence.py`, `gate.py`)
- **Statistical Validity:** Replaces naive unclustered resampling on multi-turn/session spans with **session-clustered paired bootstrap** (`cluster_ids` vectorized sum-ratio resampling, Cameron & Miller 2015) and exact stdlib `math.lgamma` **Clopper-Pearson bounds** (1934) for small-$N$ Tier-0 pass-rate lower bounds (`tier0_pass_ci95_low`) and binomial flip-rate upper error caps (`decision_flip_rate_ci95_high`).
