# AWO Prompt Optimization Research & Engineering Pack (Engine 4 — Arch 5)

> **Purpose:** Verified academic and serving-systems foundation behind AWO Engine 4 (`awo/optimizers/prompt_opt.py`, `prompt_gepa.py`, `prompt_invariants.py`, `prompt_signals.py`, `prompt_economics.py`, `prompt_eval.py`, `awo/ingestion/prompt_polyglot.py`, and `awo/codemods/prompt_file_patcher.py`).  
> **Architecture:** **Arch 5 — Hybrid 5-Stage Grammar + Trace/TextGrad Attribution + Multi-Objective GEPA + Grounded KV/Decode Economics + 4-Tier Gate**.

---

## 1. Verified Research Pillars & Engineering Rules Extracted

### Pillar 1 — Multi-Objective Reflective & Evolutionary Prompt Optimization
1. **GEPA — Lakshya A. Agrawal et al. (UC Berkeley, Stanford, Notre Dame, Databricks, MIT), *ICLR 2026 Oral*, `arXiv:2507.19457`**
   - *Core Principle:* Merges trajectory-level natural-language reflection over compound AI pipelines (reasoning paths, tool calls, outputs) with multi-objective Pareto frontier preservation rather than optimizing a scalar RL reward.
   - *Verified Empirical Results:* Outperforms RL methods such as GRPO by up to **20%** (typically **6%–10%** average gains) with up to **35x** fewer rollouts, and outperforms MIPROv2 (e.g., **+12%** on AIME-2025).
   - *AWO Engineering Rules Derived:*
     - Never conflate token count with quality in `eval_score` (eliminating circular `0.85 + 0.12*ratio + 0.03*cov` scoring). Score quality purely from empirical task metrics / defect coverage, and keep offline trace-free selection strictly **ordinal** (invariants + positive cleanliness proof + cost/token dominance).
     - Enforce **GEPA anti-overfitting**: reject any candidate prompt that leaks sample-specific trace instance literals (`INV-\d+`, `ORD-\d+`, UUIDs, dates, long numeric IDs) absent from the original prompt.
2. **MIPROv2 — Krista Opsahl-Ong et al. (Stanford NLP / DSPy), *EMNLP 2024*, `arXiv:2406.11695`**
   - Jointly optimizes instructions and few-shot demonstrations across multi-stage programs using data-aware proposal strategies and surrogate evaluation over execution trajectories.
   - *AWO Rule:* Treat few-shot demonstration blocks, CrewAI `role`/`goal`/`backstory`, and `user_prompt_template` alongside `system_prompt`, pruning duplicated example clusters while preserving unique demonstrations.
3. **ProTeGi (APO) — Reid Pryzant, Dan Iter et al. (Microsoft), *EMNLP 2023*, `arXiv:2305.03495` & PromptWizard — Eshaan Agarwal et al. (Microsoft), `arXiv:2405.18369`**
   - Computes natural-language critiques ("textual gradients") from failure minibatches paired with beam search / feedback-driven critique-and-synthesize refinement.
   - *AWO Rule:* Feed compact `budget_packer` diagnostic cards containing multi-task defect samples cleanly into bounded `temperature=0.0` reflection rather than rewriting blindly without failure context.
4. **OPRO — Chengrun Yang et al. (Google DeepMind), *ICLR 2024* & EvoPrompt — Qingyan Guo et al. (Microsoft Research), *ICLR 2024***
   - Natural-language meta-optimization trajectories and evolutionary crossover operators over discrete prompts.
   - *AWO Rule:* Combine complementary Pareto variants (`crossover_pareto_variants`) only while strictly preserving semantic polarities, numeric thresholds, schema fields, and template delimiters.

### Pillar 2 — Multi-Agent / Multi-Step Computation Graph Credit Assignment
5. **TextGrad — Mert Yuksekgonul, Federico Bianchi, Joseph Boen, Sheng Liu, Zhi Huang, Carlos Guestrin, James Zou, *Nature* 2025, `arXiv:2406.07496`**
   - Treats compound AI pipelines as computation graphs and backpropagates natural-language textual feedback from downstream loss/verifier nodes to upstream prompt variables.
6. **Trace / OptoPrime — Ching-An Cheng, Allen Nie, Adith Swaminathan (Microsoft Research), *NeurIPS 2024*, `arXiv:2406.16218`**
   - Captures full execution traces across general computational workflows and attributes downstream errors back to exact upstream nodes/parameters.
   - *AWO Rules Derived:*
     - Walk reverse `WorkflowGraph` edges up to a configurable safety bound (`MAX_CREDIT_HOPS_BOUND = 2`) from failing downstream gates/validators to upstream producers whose shared consumed fields contributed to the failure, even when the upstream span logged `status="ok"`.
     - Mine all task modalities—not just JSON decode errors—including malformed `tool_calls` arguments/names, code/SQL `Traceback`/`SyntaxError`/`AssertionError` sandbox failures, and policy validator rejections.

### Pillar 3 — Structure-Preserving Compression & Decode Verbosity Control
7. **LongLLMLingua — Huiqiang Jiang et al., *ACL 2024*, `arXiv:2310.06839` & LLMLingua-2 — Zhuoshi Pan, Qianhui Wu, Huiqiang Jiang et al. (Microsoft Research), *Findings of ACL 2024*, `arXiv:2403.12968`**
   - Shows long raw prompts suffer computational bloat and "lost in the middle" position bias; preserving structural anchors while stripping redundant tokens achieves up to **94%** cost reduction (LooGLE), up to **+21.4%** accuracy gains on NaturalQuestions (GPT-3.5-Turbo), and **1.4x–2.6x** end-to-end latency speedup on ~10k-token contexts, while *LLMLingua-2* shows faithful task-agnostic token/structure preservation.
   - *AWO Rules Derived:*
     - Decompose prompts via grammar/syntax lexer (`prompt_polyglot` + `prompt_invariants`) so fenced code blocks, Jinja2/Mustache/TS/Go/Ruby/Python template slots (`{{ }}`, `{% %}`, `${}`, `#{}` , `{{.}}`, `{x}`, `%s`, `$var`), and XML boundary tags stay verbatim.
     - Normalize and compress **indented** YAML/Markdown/triple-quoted prose lines cleanly without destroying indentation, and chunk prompts above `SECTION_CHUNK_THRESHOLD = 1800` tokens by section with dynamic `max_tokens` so multi-thousand-token prompts never truncate at `1024` tokens.
8. **TALE — Tingxu Han et al., *Findings of ACL 2025*, `arXiv:2412.18547` & Concise Chain-of-Thought (CCoT) — Matthew Renze & Erhan Guven, *FLLM 2024*, `arXiv:2401.05618`**
   - *CCoT* demonstrates encouraging conciseness reduces average output lengths substantially (~**48%** on multiple-choice benchmarks) with associated reasoning accuracy trade-offs; *TALE* calibrates token budgets dynamically to problem complexity rather than enforcing uniform brevity.
   - *AWO Rules Derived (Complexity & Quantitative Safety Guard):*
     - Target excessive decode verbosity (`mean_completion_tokens >= 300` or `decode_cost_share >= 0.65` with `call_count >= 5`) where output tokens drive 3x–5x USD cost and sequential HBM decode latency.
     - Strictly **exclude** `is_validation_gate`, high-complexity synthesis, high-temperature creative nodes, AND `light`-tier / small models on arithmetic/quantitative nodes (`calculate`, `formula`, `tax`, `%`, etc.) unless verified with `0` decision flips by `VerificationGate`.

### Pillar 4 — KV Prefix Economics, Prefill (TTFT) vs. Decode (TPOT) Physics & Invariants
9. **Prefill vs. Decode Serving Physics & KV Prefix Caching:**
   - Cloud LLM inference bills cached prefix reads at discounted rates (`CatalogModelSpec.cache_read_price_per_token_usd`, with documented fallback ratios `anthropic: 0.10`, `gemini/google: 0.25`, `openai/openrouter/groq: 0.50` matching `awo/providers/base.py`) vs. full uncached `prompt_price_per_token_usd` and higher `completion_price_per_token_usd`.
   - Active inference latency decomposes cleanly into **Prefill Time (`TTFT`)** over *uncached* input `(1 - r_cache) * T_in` and sequential memory-bandwidth **Decode Time (`TPOT`)** over output tokens `T_out`:
     $$\Delta C_{1k} = 1000 \cdot \Big(\Delta T_{\text{in}} \big((1 - r_{\text{cache}}) P_{\text{in}} + r_{\text{cache}} P_{\text{cache\_read}}\big) + \Delta T_{\text{out}} P_{\text{out}}\Big)$$
     $$\Delta L_{\text{pref}} = \frac{(1 - r_{\text{cache}})\Delta T_{\text{in}}}{S_{\text{pref}}}, \qquad \Delta L_{\text{dec}} = \frac{\Delta T_{\text{out}}}{S_{\text{dec}}}, \qquad \text{latency\_delta\_pct} = \frac{\Delta L_{\text{pref}} + \Delta L_{\text{dec}}}{\max(L_{\text{obs}}, L_{\text{prefill}} + L_{\text{decode}})} \cdot 100\%$$
   - Eliminates both the 4x–10x uncached static-prompt savings inflation and the heuristic `min(20.0, tok_pct * 0.4)` latency formula.
10. **Polarity-Normalized Semantic & Legacy Invariants:**
    - Consolidates rule synonyms (`PROHIBIT` / `REQUIRE` / `FORMAT_JSON`) instead of exact-word locks (`_CONSTRAINT_TOKENS_RE`), while restoring numeric threshold locks (`>= 1000`, enums, schema keys), `_FORBIDDEN_NEW_CAPABILITY_PHRASES` guards, and 6-gram / repeated enum detection.

---

## 2. Arch 5 Layer Architecture & Cross-Engine Hygiene

| Engine 4 Component | Mechanism | Guaranteed Property |
| :--- | :--- | :--- |
| **Polyglot Lexer & Patchers** (`prompt_polyglot.py`, `prompt_file_patcher.py`, `python_codemod.py`, `ts_codemod.py`) | `100%` Deterministic AST/Grammar | Preserves all polyglot slots, XML tags, indented blocks, Jinja/YAML/TOML/MD/JSON syntax, and scoped TS/Python edits. |
| **Trace Miner & Credit Propagation** (`prompt_signals.py`) | `100%` Deterministic Graph & Span Analysis | Mines JSON, tool-schema, code/SQL tracebacks, validator rejections, decode verbosity, and multi-hop upstream blame. |
| **Invariants & Economics** (`prompt_invariants.py`, `prompt_economics.py`) | `100%` Deterministic Polarity + Catalog Math | Protects polarity, numeric constants, enums, anti-overfit entity lock, post-Engine-7 `effective_prompt_tokens`, KV read share, and TTFT/TPOT physics. |
| **Reflective Evolution & Cache** (`prompt_gepa.py`, `prompt_opt.py`, `prompt_eval.py`) | Bounded Hybrid Reflection + WAL SQLite `awo_prompt_reflection_cache` | Auto-wired when provider configured, section-chunked `> 1800` tok with dynamic `max_tokens`, deterministic cache replay, decoupled Pareto / ordinal dominance. |
| **Orchestration & MCP** (`orchestrator.py`, `directive_builder.py`, `context_probes.py`) | Symmetrical Conflict Graph + IP-Safe Opaque Loop | Enforces `consolidation_overlap` + prefix/rule conflict links, neutral directives (`FORBIDDEN_IP_TERMS` clean), and 4-Tier `0`-flip verification. |
