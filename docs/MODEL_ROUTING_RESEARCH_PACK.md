# AWO Universal Model Routing & Cascade Research Pack (Engine 2 — Arch 5)

> **Purpose:** Authoritative research, systems-engineering, and mathematical foundation behind AWO v2.1.1 Engine 2 (`awo/providers/openrouter_catalog.py`, `awo/optimizers/{routing_models,routing_shortlist,routing_tournament,routing_ledger,model_routing}.py`, `awo/gateway/runtime_router.py`, and `awo/mcp/routing_probes.py`).  
> **Architecture:** **Arch 5 — Dual-Mode Hybrid (Compile-Time Live Catalog + Empirical Shadow Tournament + WAL Hysteresis Pinning Ledger + Runtime Proxy 1-Hop Cascade & Failover)**.

---

## 1. Academic Foundations & 2023–2026 Breakthroughs

1. **Standalone Cascading & Routing Pioneers**
   - **FrugalGPT** (*Chen et al., 2023*) & **AutoMix** (*Aggarwal et al., 2024*): Established cheap-first execution with verifier escalation on low-confidence generations, achieving significant API cost reductions at matched accuracy.
   - **HybridLLM** (*Ding et al., ICLR 2024*) & **RouteLLM** (*Ong et al., LMSYS 2025*): Pre-generation query difficulty routing using preference-trained routers over strong/weak pairs.
2. **Unified Routing + Cascading Optimality**
   - **Cascade Routing** (*Dekoninck, Baader, Vechev — ETH Zurich, ICML 2025*): Formally proved that **unified routing + cascading strictly dominates both pure pre-generation routing and pure sequential cascading**, modeling "stop" and all unqueried models as peer actions with exact expected cost $C = C_{\text{fast}} + e \cdot C_{\text{strong}}$.
   - **Quality-Estimator-Free Cascade Routing & EquiRouter** (*2025–2026*): Demonstrated **Prediction-Decision Mismatch** and **Routing Collapse** when heuristic regression scorers drive routing thresholds; replacing heuristic confidence guesses with **execution-graded verification** (AWO's 4-Tier Gate with `max_decision_flips=0`) eliminates silent regression collapse.
3. **Dynamic / Unseen Open-Catalog Routing (Zero Hardcoding)**
   - **UniRoute** (*Jitkrittum et al., Google, 2025/2026*): Enables routing across 30+ unseen models at test time using behavior profiles over representative anchor prompts without retraining model-specific weights. AWO generalizes this directly via our fixed-seed `N=15` stratified trace shadow tournament over live OpenRouter slugs.
   - **IRT-Router** (*Song et al., 2025*) & **PILOT** (*Panda et al., 2025*): Latent ability/difficulty modeling for cold-start interpretability and multi-choice knapsack latency/budget enforcement.
4. **Multi-Agent Workflow-Aware Routing**
   - **GraphRouter** (*Feng et al., ICLR 2025*), **MasRouter** (*Yue et al., 2025*), and **Plan-Time Model Routing / PaR** (*2026*): Showed that step-level routing inside workflows MUST condition on DAG structural criticality (validation gates, retry-loop amplification, fan-in/fan-out, and execution-graded invariants) rather than isolated single-turn prompts.
5. **Empirical Benchmark Realities**
   - **RouterBench** (*2024*), **RouterEval** (*2025* — 8,500+ models), and **LLMRouterBench** (*Findings of ACL 2026* — 400k+ instances, 33 models): Highlighted the **Evaluation Paradox** (complex neural routers often fail to beat simple calibrated baselines) and proved **Curation over Scale** — curating a diverse Pareto **Top-K (`K=5`) shortlist** vastly outperforms unstructured selection over 300+ noisy endpoints.

---

## 2. Production Industry Ecosystem & OpenRouter Telemetry Contract

- **OpenRouter Live Catalog (`GET /api/v1/models`):** Supplies `id`, permanent `canonical_slug`, `context_length`, `top_provider.{context_length,max_completion_tokens}`, nullable `expiration_date`, `architecture.{input_modalities,output_modalities}`, `pricing.{prompt,completion,input_cache_read}` (where `-1` flags dynamic meta-routers like `openrouter/auto`), and `supported_parameters` (`tools`, `structured_outputs`, `response_format`, `reasoning`).
- **OpenRouter Endpoint Telemetry (`GET /api/v1/models/{author}/{slug}/endpoints`):** Authenticated requests return backend `status` (`up`/`degraded`/`down`), `uptime_last_30m`, `latency_last_30m.{p50,p75,p90,p99}`, `throughput_last_30m.{p50,p75,p90,p99}`, and `zdr` / `data_collection == "deny"`. Null-safe handling preserves offline/unauthenticated stability.
- **Native Serving Primitives:** `:nitro` (`provider.sort: "throughput"`), `:floor` (`provider.sort: "price"`), `provider.zdr: true`, and native `models: [primary, *fallback_chain]` failover arrays.
- **Industry Comparisons:** *Not Diamond* (managed <60ms preference router), *Martian* (Model Mapping), *vLLM Semantic Router* (Go/Rust Envoy proxy), and *TypeSafe JEV* (`typesafe/jev-1.14` non-autoregressive System One typed classifier).

---

## 3. Architecture Evaluation Matrix (Arch 1–5) & Selection Rationale

| Dimension | Arch 1: Heuristic Only | Arch 2: JEV Only | Arch 3: Shadow Tournament | Arch 4: Online Bandits | **Arch 5: Dual-Mode Hybrid (Chosen)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0-Flip Safety** | Low | Medium | **Very High** | Medium-High | **Highest** (4-Tier Gate + 1-hop safeguard) |
| **Cost Savings** | Medium | Medium | High | High | **Highest** (post-bloat weighted `(p,c,cache)` + cascade) |
| **Runtime Latency** | 0 ms | +RTT | **0 ms pinned** | +bandit RTT | **Optimal** (`<5ms` SQLite pin + optional 1-hop) |
| **Determinism** | Medium | Medium | **100%** | Low (drift) | **100%** (quantized hash + hysteresis ledger) |
| **Unseen Catalog Adaptability** | High | High | **Very High** | High | **Very High** (zero hardcoded slugs + auto-eviction) |

---

## 4. Layer Assignment Matrix & Formal Reproducibility Math

1. **100% Deterministic Layers:**
   - **Live Catalog Sync & Quantization:** Snap latency to `100ms` buckets, throughput to `10 TPS` buckets, uptime to floored integer `%`, and cost/1k to `4` decimal places before computing `catalog_hash = SHA-256(...)`. Eliminates ±30ms live telemetry noise churn.
   - **Hard Eligibility Filter:** Excludes `pricing < 0`, `expiration_date <= now + 14d`, insufficient `context_length` (`< 1.25 * max(raw_p, eff_p) + c_req`), missing `tools` / `response_format` / `reasoning` / modalities, missing `ZDR` (when required), `status == "down"`, or `uptime < 95%`.
   - **Exact Weighted Cost Math:** Uses post-Engine-7 `(effective_prompt_tokens, mean_completion_tokens, cache_read_ratio)` — never unweighted `input + output`.
   - **Pareto-Band `Top-K=5` Shortlist:** 2D non-dominated layers over `(cost_1k_q, p50_ms_q)` choosing `cheapest_viable`, `budget_balanced`, `mid_tier`, `speed_leader`, and `baseline` with total-order `canonical_slug` tie-breaking.
2. **Fast Non-Autoregressive Classifier (`typesafe/jev-1.14`, cached by `node_fingerprint_hash`, deterministic offline fallback):** Classifies `(low, medium, high)` reasoning need at `temperature=0` only when offline heuristic ambiguity benefits from task semantics.
3. **Budgeted Empirical Execution (`N=15` Stratified Spans, `<= $0.15/node`, 4-Tier Gate + Paired Bootstrap):**
   - Evaluates up to `15` deterministic spans across 4 strata (`edge/tool/retry`, `complex/top-Q`, `typical/IQR`, `short/bottom-Q`) via `VerificationGate(..., max_decision_flips=0)` and `paired_bootstrap_ci(..., seed=42)`.
   - Evaluates 1-hop Cascade Policy whenever an affordable challenger fails `0 < e <= 0.35` samples that escalate cleanly to baseline with `0` net flips (`p90 <= 1.15x` baseline).
4. **Content-Addressed Hysteresis Pinning (`ModelRoutingLedger`):**
   - Keys by `(workflow_hash, node_id, policy_hash)`. Holds pinned model $M_{\text{pin}}$ unless:
     1. **Forced Eviction:** missing from catalog, expiring `<= 14d`, violates hard constraints / latency ceiling, or flips a decision on current traces; OR
     2. **Hysteresis Switch:** challenger achieves `0` flips, $\ge 15\%$ relative cost reduction vs. $M_{\text{pin}}$, AND `CI95_low > 0`.
