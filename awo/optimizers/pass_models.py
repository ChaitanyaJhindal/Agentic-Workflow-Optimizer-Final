"""
Compiler IR State, Pass Lineage & Branch Models for 4-Tier AWOPassManager (`<= 210L`).
Defines canonical `WorkflowState` snapshots, deterministic cost/latency/hash evaluators,
and Pareto branch output contracts with zero double-counting by construction.
"""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import json
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from awo.ir.models import AgentNode, ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.providers.base import estimate_cost_usd

PassTier = Literal["canonicalize", "topology", "lowering", "layout"]
BranchKind = Literal["cost_optimal", "latency_optimal", "balanced"]


class AppliedPassStep(BaseModel):
    tier: PassTier
    pass_name: str
    candidate_ids: List[str] = Field(default_factory=list)
    target_nodes: List[str] = Field(default_factory=list)
    cost_before_1k_usd: float = 0.0
    cost_after_1k_usd: float = 0.0
    incremental_savings_1k_usd: float = 0.0
    latency_before_ms: float = 0.0
    latency_after_ms: float = 0.0
    tokens_before: float = 0.0
    tokens_after: float = 0.0
    invalidated_analyses: List[str] = Field(default_factory=list)


class WorkflowState(BaseModel):
    graph: WorkflowGraph
    stats: WorkflowStats
    traces: List[ExecutionTrace] = Field(default_factory=list)
    causal_pins: List[str] = Field(default_factory=list)
    invalidated_analyses: List[str] = Field(default_factory=list)
    lineage: List[AppliedPassStep] = Field(default_factory=list)
    branch_id: str = "baseline"
    effective_prompt_tokens_by_node: Dict[str, int] = Field(default_factory=dict)
    effective_model_by_node: Dict[str, str] = Field(default_factory=dict)
    state_hash: str = ""


class CompiledBranchPlan(BaseModel):
    branch_id: BranchKind
    objective: str
    initial_cost_1k_usd: float = 0.0
    final_cost_1k_usd: float = 0.0
    exact_savings_1k_usd: float = 0.0
    initial_latency_ms: float = 0.0
    final_latency_ms: float = 0.0
    latency_reduction_pct: float = 0.0
    final_node_count: int = 0
    candidates: List[OptimizationCandidate] = Field(default_factory=list)
    lineage: List[AppliedPassStep] = Field(default_factory=list)
    final_graph: Dict[str, Any] = Field(default_factory=dict)
    final_stats: Dict[str, Any] = Field(default_factory=dict)
    causal_pins_honored: List[str] = Field(default_factory=list)
    fixpoint_converged: bool = True
    pareto_dominant: bool = True


class CompilerPipelineResult(BaseModel):
    branches: List[CompiledBranchPlan] = Field(default_factory=list)
    selected_branch_id: str = "balanced"
    pareto_branch_ids: List[str] = Field(default_factory=list)
    tier1_fixpoint_passes: int = 1
    tier3_recheck_triggered: bool = False
    causal_pins: List[str] = Field(default_factory=list)
    baseline_cost_1k_usd: float = 0.0
    baseline_latency_ms: float = 0.0
    all_discovered_candidates: List[OptimizationCandidate] = Field(default_factory=list)
    context_audit: Optional[Dict[str, Any]] = None
    parallel_diagnostics: Optional[Dict[str, Any]] = None
    routing_audit: Optional[Dict[str, Any]] = None
    consolidation_plan: Optional[Dict[str, Any]] = None


def is_node_pinned(node_id: str, causal_pins: Sequence[str]) -> bool:
    """True when `node_id` is frozen by an append-only causal pin (verbatim, prefix:, or node:block)."""
    return any(p == node_id or p == f"prefix:{node_id}" or p.startswith(f"{node_id}:") for p in causal_pins)


def _node_token_pair(node: AgentNode, stats: WorkflowStats) -> Tuple[float, float]:
    ns = stats.node_stats.get(node.node_id)
    pt = float(ns.mean_prompt_tokens) if ns and ns.mean_prompt_tokens > 0 else float(max(120, node.prompt.estimated_prompt_tokens or 150))
    ct = float(ns.mean_completion_tokens) if ns and ns.mean_completion_tokens > 0 else 80.0
    return pt, ct


def compute_state_cost_1k(graph: WorkflowGraph, stats: WorkflowStats) -> float:
    """Deterministic total 1k-run USD cost over active (non-deterministic) nodes."""
    total = 0.0
    for n in graph.nodes:
        if n.kind == "deterministic":
            continue
        ns = stats.node_stats.get(n.node_id)
        if ns is not None and ns.mean_cost_usd > 0:
            total += float(ns.mean_cost_usd) * 1000.0
        else:
            pt, ct = _node_token_pair(n, stats)
            total += estimate_cost_usd(n.model.model_id or "openai/gpt-oss-120b", int(pt), int(ct)) * 1000.0
    return round(total, 6)


def _node_latency(node: AgentNode, stats: WorkflowStats) -> float:
    if node.kind == "deterministic":
        return 5.0
    ns = stats.node_stats.get(node.node_id)
    if ns is not None and ns.mean_latency_ms > 0:
        return float(ns.mean_latency_ms)
    pt, ct = _node_token_pair(node, stats)
    return max(120.0, pt * 0.15 + ct * 8.0)


def compute_state_latency_ms(graph: WorkflowGraph, stats: WorkflowStats) -> float:
    """Critical-path latency collapsing `parallel_wave_id` siblings into `max(wave_latencies)`."""
    if not graph.nodes:
        return 0.0
    unit_map: Dict[str, str] = {}
    unit_lat: Dict[str, float] = {}
    for n in graph.nodes:
        wid = str((n.metadata or {}).get("parallel_wave_id") or "")
        uid = f"wave:{wid}" if wid else n.node_id
        unit_map[n.node_id] = uid
        unit_lat[uid] = max(unit_lat.get(uid, 0.0), _node_latency(n, stats))

    units = list(unit_lat.keys())
    adj: Dict[str, Set[str]] = defaultdict(set)
    preds: Dict[str, Set[str]] = defaultdict(set)
    undir: Dict[str, Set[str]] = defaultdict(set)
    indeg: Dict[str, int] = {u: 0 for u in units}
    for e in graph.edges:
        u = unit_map.get(e.source_node)
        v = unit_map.get(e.target_node)
        if u and v and u != v and v not in adj[u]:
            adj[u].add(v)
            preds[v].add(u)
            undir[u].add(v)
            undir[v].add(u)
            indeg[v] += 1

    q: deque[str] = deque([u for u in units if indeg[u] == 0])
    topo: List[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != len(units):
        return round(sum(unit_lat.values()), 2)

    dp: Dict[str, float] = {}
    for u in topo:
        dp[u] = unit_lat[u] + max((dp[p] for p in preds[u]), default=0.0)

    seen: Set[str] = set()
    total_ms = 0.0
    for u in units:
        if u in seen:
            continue
        comp: List[str] = []
        bfs = deque([u])
        seen.add(u)
        while bfs:
            cur = bfs.popleft()
            comp.append(cur)
            for nb in undir[cur]:
                if nb not in seen:
                    seen.add(nb)
                    bfs.append(nb)
        total_ms += max(dp[c] for c in comp)
    return round(total_ms, 2)


def compute_state_tokens(graph: WorkflowGraph, stats: WorkflowStats) -> float:
    total = 0.0
    for n in graph.nodes:
        if n.kind == "deterministic":
            continue
        pt, ct = _node_token_pair(n, stats)
        total += pt + ct
    return round(total, 2)


def compute_state_hash(state: WorkflowState) -> str:
    """Canonical SHA-256[:16] fingerprint of the IR topology, models, prompts, tokens, waves, and pins."""
    node_rows = []
    for n in sorted(state.graph.nodes, key=lambda x: x.node_id):
        pt, ct = _node_token_pair(n, state.stats)
        p_hash = hashlib.sha256((n.prompt.system_prompt or "").encode("utf-8")).hexdigest()[:12]
        wid = str((n.metadata or {}).get("parallel_wave_id") or "")
        node_rows.append((n.node_id, n.kind, n.model.model_id, p_hash, round(pt), round(ct), wid, tuple(sorted(n.input_fields))))
    edge_rows = sorted((e.source_node, e.target_node, tuple(sorted(e.fields_passed))) for e in state.graph.edges)
    payload = {"nodes": node_rows, "edges": edge_rows, "pins": sorted(set(state.causal_pins))}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_branch_plan(
    b_id: BranchKind,
    objective_desc: str,
    w0: WorkflowState,
    w_end: WorkflowState,
    cands: List[OptimizationCandidate],
    *,
    fixpoint_converged: bool,
) -> CompiledBranchPlan:
    """Build exact before/after `CompiledBranchPlan` over virtual IR states with zero double-counting."""
    init_c = compute_state_cost_1k(w0.graph, w0.stats)
    fin_c = compute_state_cost_1k(w_end.graph, w_end.stats)
    init_l = compute_state_latency_ms(w0.graph, w0.stats)
    fin_l = compute_state_latency_ms(w_end.graph, w_end.stats)
    lat_pct = round(max(0.0, ((init_l - fin_l) / max(1.0, init_l)) * 100.0), 2) if init_l > 0 else 0.0
    uniq_cands: List[OptimizationCandidate] = []
    seen_cids: Set[str] = set()
    for c in cands:
        if c.candidate_id not in seen_cids:
            seen_cids.add(c.candidate_id)
            uniq_cands.append(c)
    return CompiledBranchPlan(
        branch_id=b_id, objective=objective_desc, initial_cost_1k_usd=init_c, final_cost_1k_usd=fin_c,
        exact_savings_1k_usd=round(max(0.0, init_c - fin_c), 6), initial_latency_ms=init_l, final_latency_ms=fin_l,
        latency_reduction_pct=lat_pct, final_node_count=len(w_end.graph.nodes), candidates=uniq_cands,
        lineage=list(w_end.lineage), final_graph=w_end.graph.model_dump(), final_stats=w_end.stats.model_dump(),
        causal_pins_honored=sorted(set(w_end.causal_pins)), fixpoint_converged=fixpoint_converged,
    )


def select_pareto_branches(branches: List[CompiledBranchPlan], objective: str) -> Tuple[str, List[str]]:
    """Mark non-dominated Pareto branches and select the winner matching `objective`."""
    if not branches:
        return "balanced", []
    pareto_ids: List[str] = []
    for a in branches:
        dom = any(
            b is not a and b.exact_savings_1k_usd >= a.exact_savings_1k_usd and b.latency_reduction_pct >= a.latency_reduction_pct
            and (b.exact_savings_1k_usd > a.exact_savings_1k_usd or b.latency_reduction_pct > a.latency_reduction_pct)
            for b in branches
        )
        a.pareto_dominant = not dom
        if not dom:
            pareto_ids.append(a.branch_id)
    if objective == "cost":
        best = max(branches, key=lambda b: (b.exact_savings_1k_usd, b.latency_reduction_pct))
    elif objective == "latency":
        best = max(branches, key=lambda b: (b.latency_reduction_pct, b.exact_savings_1k_usd))
    else:
        best = max(branches, key=lambda b: (b.exact_savings_1k_usd * 100.0 + b.latency_reduction_pct * 0.5, b.branch_id))
    return best.branch_id, pareto_ids
