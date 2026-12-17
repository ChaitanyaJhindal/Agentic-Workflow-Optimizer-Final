"""
Merge-Invariant Clause Union, Objective Extraction, Composite Prompt Synthesis,
and Flag-Free Graph Materialization (`<= 270L`).
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from awo.config import run_coro_safely
from awo.ir.models import AgentNode, DataEdge, ExecutionTrace, ModelConfig, NodeTelemetryStats, PromptTemplate, ToolSpec, WorkflowGraph, WorkflowStats
from awo.optimizers.consolidation_models import ChainSegmentSolution, CompositePromptSpec
from awo.optimizers.prompt_opt import count_tokens
from awo.optimizers.routing_models import CatalogSnapshot
from awo.providers.base import BaseLLMProvider, LLMRequest, MODEL_PRICING_CATALOG

_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")
_SLOT_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_.]*\}")
_GUARD_RE = re.compile(r"\b(?:MUST\s+NEVER|MUST\s+NOT|DO\s+NOT|MUST|NEVER|ALWAYS)\b")


def extract_canonical_clauses(node: AgentNode) -> List[str]:
    """Deterministically normalize node prompt/role/goal into deduplicated atomic clauses."""
    parts: List[str] = []
    if node.prompt.system_prompt:
        parts.append(node.prompt.system_prompt)
    sys_low = (node.prompt.system_prompt or "").lower()
    for extra in (node.prompt.role, node.prompt.goal, node.prompt.backstory):
        if extra and extra.strip() and extra.strip().lower() not in sys_low:
            parts.append(extra.strip())
    raw = "\n".join(parts)
    clauses: List[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        cleaned_line = _BULLET_RE.sub("", line).strip()
        if not cleaned_line:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(cleaned_line):
            norm = _WS_RE.sub(" ", sent).strip()
            if not norm:
                continue
            key = norm.lower()
            if key not in seen:
                seen.add(key)
                clauses.append(norm)
    return clauses


def compose_canonical_clauses(nodes: Sequence[AgentNode]) -> List[str]:
    """Strictly associative, idempotent set union of canonical clauses."""
    merged: List[str] = []
    seen: set[str] = set()
    for n in nodes:
        for cl in extract_canonical_clauses(n):
            k = cl.lower()
            if k not in seen:
                seen.add(k)
                merged.append(cl)
    return merged


def extract_cognitive_objectives(clauses: Sequence[str]) -> List[str]:
    """Map canonical clauses into unique normalized objectives (pure set function -> associative)."""
    objs: List[str] = []
    seen: set[str] = set()
    for cl in clauses:
        tokens = re.findall(r"[a-zA-Z0-9_]+", cl.lower())
        if not tokens:
            continue
        key = " ".join(tokens[:8])
        if key not in seen:
            seen.add(key)
            objs.append(key)
    return objs


def resolve_model_economics(
    model_id: str,
    catalog_snapshot: Optional[CatalogSnapshot] = None,
) -> Tuple[int, float, float, int, float]:
    """Return `(tier_rank, input_usd_per_1m, output_usd_per_1m, context_window, base_ttft_ms)`."""
    tier_map = {"light": 1, "medium": 2, "heavy": 3}
    if catalog_snapshot is not None:
        for cm in catalog_snapshot.models:
            if cm.model_id == model_id or cm.canonical_slug == model_id:
                in_m = cm.prompt_price_per_token_usd * 1_000_000.0
                out_m = cm.completion_price_per_token_usd * 1_000_000.0
                if cm.legacy_tier in tier_map:
                    tr = tier_map[cm.legacy_tier]
                else:
                    tr = 1 if in_m < 0.25 else (2 if in_m < 1.50 else 3)
                ttft = float(cm.p50_latency_ms_q) if cm.p50_latency_ms_q else (120.0 if tr == 1 else (240.0 if tr == 2 else 360.0))
                return tr, in_m, out_m, max(4096, int(cm.context_length)), ttft

    spec = MODEL_PRICING_CATALOG.get(model_id)
    if spec is not None:
        tr = tier_map.get(spec.reasoning_tier, 2)
        ttft = 120.0 if tr == 1 else (240.0 if tr == 2 else 360.0)
        return tr, float(spec.input_price_per_million_usd), float(spec.output_price_per_million_usd), int(spec.context_window), ttft

    low = (model_id or "").lower()
    if any(k in low for k in ("nano", "mini", "lite", "flash", "8b", "20b", "haiku")):
        return 1, 0.08, 0.30, 65536, 120.0
    if any(k in low for k in ("gpt-4o", "sonnet", "opus", "235b", "120b", "pro", "70b")):
        return 3, 2.00, 8.00, 128000, 350.0
    return 2, 0.30, 0.90, 65536, 240.0


def select_dominant_model(
    nodes: Sequence[AgentNode],
    catalog_snapshot: Optional[CatalogSnapshot] = None,
) -> str:
    """Decision 2A: Strictly associative capability-dominant model selection `M*(S)`."""
    best_key: Optional[Tuple[int, float, str]] = None
    best_model = "openai/gpt-oss-120b"
    for n in nodes:
        mid = str(n.model.model_id or "openai/gpt-oss-120b")
        tr, in_m, out_m, _, _ = resolve_model_economics(mid, catalog_snapshot)
        key = (tr, round(in_m + out_m, 6), mid)
        if best_key is None or key > best_key:
            best_key = key
            best_model = mid
    return best_model


def compute_segment_external_outputs(segment: Sequence[AgentNode], graph: WorkflowGraph) -> List[str]:
    """Return sorted union of output fields required outside the merged segment."""
    seg_ids = {n.node_id for n in segment}
    ext_consumed: set[str] = set()
    nmap = graph.node_map()
    for e in graph.edges:
        if e.source_node in seg_ids and e.target_node not in seg_ids:
            ext_consumed.update(e.fields_consumed)
            if e.target_node in nmap and not e.fields_consumed:
                ext_consumed.update(nmap[e.target_node].input_fields)
    out: set[str] = set(segment[-1].output_fields)
    for n in segment[:-1]:
        for fld in n.output_fields:
            if fld in ext_consumed:
                out.add(fld)
    return sorted(out)


def verify_composite_invariants(
    segment: Sequence[AgentNode],
    composite_text: str,
    required_outputs: Sequence[str],
) -> bool:
    """Ensure every dynamic `{slot}`, MUST/NEVER guard, and active field survives synthesis."""
    if not (composite_text or "").strip():
        return False
    low = composite_text.lower()
    slots = {m for n in segment for m in _SLOT_RE.findall(n.prompt.system_prompt or "")}
    if any(s not in composite_text for s in slots):
        return False
    orig_joined = " ".join((n.prompt.system_prompt or "") for n in segment).lower()
    for fld in required_outputs:
        if fld.lower() in orig_joined and fld.lower() not in low:
            return False
    guards = {g.upper() for n in segment for g in _GUARD_RE.findall(n.prompt.system_prompt or "")}
    up = composite_text.upper()
    return all(g in up for g in guards)


def synthesize_composite_prompt(
    segment: Sequence[AgentNode],
    graph: WorkflowGraph,
    *,
    target_model: str,
    llm_provider: Optional[BaseLLMProvider] = None,
    polish_with_llm: bool = False,
) -> CompositePromptSpec:
    """Decision 3A: Deterministic associative clause-union default + opt-in invariant-checked LLM polish."""
    src_ids = [n.node_id for n in segment]
    clauses = compose_canonical_clauses(segment)
    det_prompt = "\n".join(clauses)
    req_in = list(segment[0].input_fields)
    req_out = compute_segment_external_outputs(segment, graph)
    tools = sorted({t.name for n in segment for t in n.tools})
    final_prompt = det_prompt
    mode: str = "deterministic_clause_union"

    if polish_with_llm and llm_provider is not None and clauses:
        try:
            payload = {
                "clauses": clauses,
                "required_inputs": req_in,
                "required_outputs": req_out,
                "preserve": "All {placeholders}, MUST/NEVER guards, and schema keys.",
            }
            req = LLMRequest(
                model=getattr(getattr(llm_provider, "settings", None), "openrouter_reasoning_model", None),
                temperature=0.0,
                max_tokens=min(900, max(200, count_tokens(det_prompt) + 80)),
                messages=[
                    {"role": "system", "content": "Merge clauses concisely without losing any constraint, {slot}, or output field. Output plain text clauses one per line."},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            resp = run_coro_safely(llm_provider.complete(req))
            cand_txt = "\n".join(_BULLET_RE.sub("", l).strip() for l in (resp.content or "").splitlines() if l.strip())
            if cand_txt and verify_composite_invariants(segment, cand_txt, req_out):
                final_prompt = cand_txt
                clauses = [l for l in cand_txt.splitlines() if l]
                mode = "llm_polished_closure"
        except Exception:
            pass

    return CompositePromptSpec(
        merged_node_id=f"merged_{'_'.join(src_ids)}",
        source_node_ids=src_ids,
        target_model_id=target_model,
        composite_system_prompt=final_prompt,
        canonical_clauses=clauses,
        required_input_fields=req_in,
        required_output_fields=req_out,
        unique_tools=tools,
        synthesized_via=mode,  # type: ignore[arg-type]
        invariants_preserved=verify_composite_invariants(segment, final_prompt, req_out) if final_prompt else True,
    )


def materialize_consolidated_graph(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    segments: Sequence[ChainSegmentSolution],
    traces: Optional[Sequence[ExecutionTrace]] = None,
    *,
    anonymize_ids: bool = False,
    reset_estimated_tokens: bool = False,
) -> Tuple[WorkflowGraph, WorkflowStats]:
    """Pure, flag-free graph/stats rewriter preserving zero consolidation hints/metadata."""
    nmap = graph.node_map()
    seg_by_member: Dict[str, ChainSegmentSolution] = {}
    member_to_merged: Dict[str, str] = {}
    for seg in segments:
        if len(seg.segment_nodes) < 2:
            continue
        mid = seg.composite_prompt_spec.merged_node_id
        for nid in seg.segment_nodes:
            seg_by_member[nid] = seg
            member_to_merged[nid] = mid

    new_nodes: List[AgentNode] = []
    new_nstats: Dict[str, NodeTelemetryStats] = {}
    seen_merged: set[str] = set()

    for n in graph.nodes:
        nid = n.node_id
        if nid in member_to_merged:
            mid = member_to_merged[nid]
            if mid in seen_merged:
                continue
            seen_merged.add(mid)
            seg = seg_by_member[nid]
            spec = seg.composite_prompt_spec
            tool_map: Dict[str, ToolSpec] = {}
            for sn in seg.segment_nodes:
                for t in nmap[sn].tools:
                    tool_map.setdefault(t.name, t.model_copy(deep=True))
            head_node = nmap[seg.segment_nodes[0]]
            new_nodes.append(
                AgentNode(
                    node_id=mid,
                    label=mid,
                    framework=head_node.framework,
                    kind="llm_call",
                    model=ModelConfig(provider=head_node.model.provider, model_id=seg.target_model_id),
                    prompt=PromptTemplate(
                        system_prompt=spec.composite_system_prompt,
                        estimated_prompt_tokens=0 if reset_estimated_tokens else seg.deduped_prompt_tokens,
                        output_schema_fields=list(spec.required_output_fields),
                    ),
                    tools=list(tool_map.values()),
                    input_fields=list(spec.required_input_fields),
                    output_fields=list(spec.required_output_fields),
                    source_file=head_node.source_file,
                    pure_computation=True,
                    purity_status="verified_pure",
                    is_validation_gate=False,
                    metadata={},
                )
            )
            h_stat = stats.node_stats.get(head_node.node_id)
            calls = h_stat.call_count if h_stat else 0
            if calls > 0:
                new_nstats[mid] = NodeTelemetryStats(
                    node_id=mid,
                    call_count=calls,
                    mean_prompt_tokens=float(seg.deduped_prompt_tokens),
                    mean_completion_tokens=float(seg.effective_completion_tokens),
                    mean_total_tokens=float(seg.deduped_prompt_tokens + seg.effective_completion_tokens),
                    mean_cost_usd=round(seg.fused_cost_usd_1k / 1000.0, 8),
                    observed_models=[seg.target_model_id],
                )
        else:
            cp = n.model_copy(deep=True)
            cp.metadata = {}
            if reset_estimated_tokens:
                cp.prompt.estimated_prompt_tokens = 0
            new_nodes.append(cp)
            if nid in stats.node_stats:
                new_nstats[nid] = stats.node_stats[nid].model_copy(deep=True)

    id_map: Dict[str, str] = {}
    if anonymize_ids:
        for idx, n in enumerate(new_nodes):
            anon = f"anon_{idx}"
            id_map[n.node_id] = anon
            n.node_id = anon
            n.label = anon
        new_nstats = {id_map.get(k, k): v.model_copy(update={"node_id": id_map.get(k, k)}) for k, v in new_nstats.items()}

    def _remap(old_id: str) -> str:
        base = member_to_merged.get(old_id, old_id)
        return id_map.get(base, base)

    new_edges: List[DataEdge] = []
    seen_e: set[Tuple[str, str, str]] = set()
    for e in graph.edges:
        s, t = _remap(e.source_node), _remap(e.target_node)
        if s == t:
            continue
        k = (s, t, e.edge_kind)
        if k not in seen_e:
            seen_e.add(k)
            new_edges.append(e.model_copy(update={"source_node": s, "target_node": t}))

    for n in new_nodes:
        n.dependencies = sorted({_remap(e.source_node) for e in new_edges if e.target_node == n.node_id})

    new_graph = WorkflowGraph(
        workflow_id=graph.workflow_id,
        name=graph.name,
        root_dir=graph.root_dir,
        languages=list(graph.languages),
        frameworks_detected=list(graph.frameworks_detected),
        nodes=new_nodes,
        edges=new_edges,
        source_files=list(graph.source_files),
    )
    new_stats = stats.model_copy(update={"node_stats": new_nstats})
    return new_graph, new_stats
