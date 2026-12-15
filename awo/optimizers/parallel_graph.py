"""
Engine 3 Layer 1 Compiler & Graph Engine (`<= 350L`):
Tarjan SCC cycle condensation, safe relaxation of unconditional `control_flow` edges,
shared-state-scoped Bernstein RAW/WAR/WAW interference with reducers, 3-state purity,
true baseline-vs-projected CPM delta, and rate-limit/KV cold-start guards.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

from awo.ingestion.shared import classify_purity_tri_state
from awo.ir.models import AgentNode, DataEdge, WorkflowGraph
from awo.ir.parallel_models import (
    BernsteinConflict,
    PurityStatus,
)


def resolve_node_purity_status(node: AgentNode) -> PurityStatus:
    """Resolve 3-state purity cleanly while preserving pure-programmatic IR compatibility."""
    if node.purity_status in ("verified_pure", "known_impure", "unknown_opaque"):
        return node.purity_status  # type: ignore[return-value]
    if not node.pure_computation or any(not t.is_pure for t in node.tools):
        return "known_impure"
    pf = node.metadata.get("parallel_forensics") or {}
    if pf.get("purity_hint") == "unknown_opaque":
        return "unknown_opaque"
    if any(classify_purity_tri_state(t.name) == "unknown_opaque" for t in node.tools):
        return "unknown_opaque"
    return "verified_pure"


def _has_inspected_io(node: AgentNode) -> bool:
    pf = node.metadata.get("parallel_forensics") or {}
    return bool(node.input_fields or node.output_fields or node.write_fields or pf.get("io_inspected"))


def _node_shared_io(node: AgentNode) -> Tuple[Set[str], Set[str], Set[str], Set[str], Set[str], bool]:
    """Return `(I_u, O_flow_u, O_shared_u, O_raw_shared_u, reducers, has_shared)` cleanly (Fix 2)."""
    pf = node.metadata.get("parallel_forensics") or {}
    reads = set(node.input_fields) | set(pf.get("shared_state_reads") or [])
    has_shared = bool(node.framework == "langgraph" or node.write_fields or pf.get("has_shared_state"))
    shared_writes = set(node.write_fields) | set(pf.get("shared_state_writes") or [])
    if has_shared:
        shared_writes |= set(node.output_fields)
    flow_writes = set(node.output_fields) | shared_writes
    reducers = set(node.state_reducers.keys())
    raw_shared = shared_writes - reducers
    return reads, flow_writes, shared_writes, raw_shared, reducers, has_shared


def check_bernstein_pair(
    u: AgentNode,
    v: AgentNode,
    *,
    ordered: bool = False,
) -> List[BernsteinConflict]:
    """Evaluate Bernstein RAW/WAR/WAW + shared-effect interference without false local WAW collisions."""
    iu, flow_u, sh_u, raw_u, red_u, has_sh_u = _node_shared_io(u)
    iv, flow_v, sh_v, raw_v, red_v, has_sh_v = _node_shared_io(v)
    reducers = red_u | red_v
    eff_raw_u = raw_u - reducers
    eff_raw_v = raw_v - reducers
    conflicts: List[BernsteinConflict] = []

    waw = sorted(eff_raw_u & eff_raw_v)
    if waw:
        conflicts.append(BernsteinConflict(
            node_a=u.node_id, node_b=v.node_id, conflict_kind="WAW",
            shared_symbols=waw, detail=f"Both mutate shared key(s) {waw} without reducer.",
        ))

    war = sorted((iu & eff_raw_v) | (iv & eff_raw_u))
    if war:
        conflicts.append(BernsteinConflict(
            node_a=u.node_id, node_b=v.node_id, conflict_kind="WAR",
            shared_symbols=war, detail=f"Read-before-write anti-dependency on shared key(s) {war}.",
        ))

    raw_keys = sorted(flow_u & iv) if ordered else sorted((sh_u & iv) | (sh_v & iu))
    if raw_keys and not ordered and not (has_sh_u and has_sh_v):
        raw_keys = sorted((iu & sh_v) | (iv & sh_u))
    if raw_keys:
        conflicts.append(BernsteinConflict(
            node_a=u.node_id, node_b=v.node_id, conflict_kind="RAW",
            shared_symbols=raw_keys, detail=f"True data flow dependency on {raw_keys}.",
        ))

    pu, pv = resolve_node_purity_status(u), resolve_node_purity_status(v)
    if pu == "known_impure" and pv == "known_impure":
        eu = {e for t in u.tools for e in t.side_effects} or {"mutating_io"}
        ev = {e for t in v.tools for e in t.side_effects} or {"mutating_io"}
        inter = sorted(eu & ev)
        if inter:
            conflicts.append(BernsteinConflict(
                node_a=u.node_id, node_b=v.node_id, conflict_kind="SHARED_EFFECT",
                shared_symbols=inter, detail=f"Conflicting external mutations {inter}.",
            ))
    return conflicts


def compute_tarjan_sccs(
    node_ids: List[str],
    edges: List[DataEdge],
) -> Tuple[List[List[str]], List[Tuple[str, str]], Set[Tuple[str, str]], Set[str]]:
    """Run Tarjan SCC over structural edges (`data_flow` | `control_flow`) and peel loop back-edges."""
    node_set = set(node_ids)
    adj: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    edge_recs: Dict[Tuple[str, str], List[DataEdge]] = defaultdict(list)
    for e in edges:
        if e.edge_kind not in ("data_flow", "control_flow", "parallel_branch"):
            continue
        if e.source_node in node_set and e.target_node in node_set and e.source_node != e.target_node:
            edge_recs[(e.source_node, e.target_node)].append(e)
            if e.target_node not in adj[e.source_node]:
                adj[e.source_node].append(e.target_node)

    idx_cnt = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs_raw: List[List[str]] = []

    def _strong(v: str) -> None:
        nonlocal idx_cnt
        indices[v] = lowlink[v] = idx_cnt
        idx_cnt += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, [])):
            if w not in indices:
                _strong(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs_raw.append(comp)

    for nid in node_ids:
        if nid not in indices:
            _strong(nid)

    condensed = list(reversed(sccs_raw))
    cyclic_sccs = [sorted(c) for c in condensed if len(c) >= 2]
    cyclic_nodes = {n for c in cyclic_sccs for n in c}

    back_edges: Set[Tuple[str, str]] = set()
    for comp in cyclic_sccs:
        cset = set(comp)
        entries = [n for n in comp if any(p not in cset and n in adj.get(p, []) for p in node_ids)] or [comp[0]]
        dfs_st: Dict[str, int] = {}

        def _peel(u: str) -> None:
            dfs_st[u] = 1
            # Traverse forward edges before conditional back-edges so retry edges peel cleanly
            outs = sorted(
                [w for w in adj.get(u, []) if w in cset],
                key=lambda w: (1 if any(er.conditional for er in edge_recs[(u, w)]) else 0, w),
            )
            for w in outs:
                st = dfs_st.get(w, 0)
                if st == 1:
                    back_edges.add((u, w))
                elif st == 0:
                    _peel(w)
            dfs_st[u] = 2

        for ent in entries:
            if dfs_st.get(ent, 0) == 0:
                _peel(ent)

    fwd_edges = [(u, v) for u, vs in adj.items() for v in vs if (u, v) not in back_edges]
    return cyclic_sccs, fwd_edges, back_edges, cyclic_nodes


def build_relaxed_dependency_dag(
    graph: WorkflowGraph,
) -> Dict[str, Any]:
    """Apply Fix 1 unconditional `control_flow` relaxation with join-preserving bypass contraction."""
    nmap = graph.node_map()
    node_ids = [n.node_id for n in graph.nodes]
    cyclic_sccs, fwd_edges, _, cyclic_nodes = compute_tarjan_sccs(node_ids, graph.edges)

    edge_meta: Dict[Tuple[str, str], List[DataEdge]] = defaultdict(list)
    for e in graph.edges:
        edge_meta[(e.source_node, e.target_node)].append(e)

    hard_edges: Set[Tuple[str, str]] = set()
    relaxed_edges: Set[Tuple[str, str]] = set()
    partial_io_relaxed: Set[Tuple[str, str]] = set()
    all_conflicts: List[BernsteinConflict] = []

    for u, v in fwd_edges:
        recs = edge_meta.get((u, v), [])
        is_hard = any(r.edge_kind in ("data_flow", "parallel_branch") or r.conditional for r in recs)
        nu, nv = nmap[u], nmap[v]
        confs = check_bernstein_pair(nu, nv, ordered=True)
        all_conflicts.extend(confs)
        if not is_hard and recs and all(r.edge_kind == "control_flow" and not r.conditional for r in recs):
            if _has_inspected_io(nu) and _has_inspected_io(nv) and not confs:
                relaxed_edges.add((u, v))
                if not (nu.input_fields or nu.output_fields) or not (nv.input_fields or nv.output_fields):
                    partial_io_relaxed.add((u, v))
                continue
        hard_edges.add((u, v))

    # Propagate downstream joins across contracted relaxed edges so Wave X still precedes post-Wave joins
    fwd_succs: Dict[str, List[str]] = defaultdict(list)
    for u, v in fwd_edges:
        fwd_succs[u].append(v)

    contracted_edges: Set[Tuple[str, str]] = set(hard_edges)
    for u, v in relaxed_edges:
        seen_r: Set[str] = set()
        queue = [v]
        while queue:
            cur = queue.pop(0)
            for nxt in fwd_succs.get(cur, []):
                if (cur, nxt) in relaxed_edges and nxt not in seen_r:
                    seen_r.add(nxt)
                    queue.append(nxt)
                elif (cur, nxt) in hard_edges and nxt != u:
                    contracted_edges.add((u, nxt))

    # Enforce pairwise transitive precedence across nodes ordered along relaxed chains
    reach: Dict[str, Set[str]] = {}
    for nid in node_ids:
        seen: Set[str] = set()
        st = list(fwd_succs.get(nid, []))
        while st:
            x = st.pop()
            if x not in seen:
                seen.add(x)
                st.extend(fwd_succs.get(x, []))
        reach[nid] = seen
    for u in node_ids:
        for v in reach[u]:
            if (u, v) not in contracted_edges:
                confs = check_bernstein_pair(nmap[u], nmap[v], ordered=True)
                if confs:
                    contracted_edges.add((u, v))
                    all_conflicts.extend(confs)

    # Propagate hard predecessors across observed_execution_order so post-root steps aren't promoted ahead of root
    obs_pairs = [
        (e.source_node, e.target_node)
        for e in graph.edges
        if e.edge_kind == "observed_execution_order" and e.source_node in nmap and e.target_node in nmap
    ]
    for u, v in obs_pairs:
        preds_u = [p for p, x in contracted_edges if x == u]
        for p in preds_u:
            if p != v and (p, v) not in contracted_edges and u not in reach.get(v, set()):
                contracted_edges.add((p, v))

    # Kahn topological waves over contracted DAG
    indeg: Dict[str, int] = {nid: 0 for nid in node_ids}
    succs: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    for u, v in sorted(contracted_edges):
        if v not in succs[u]:
            succs[u].append(v)
            indeg[v] += 1
    frontier = sorted([nid for nid, d in indeg.items() if d == 0])
    waves: List[List[str]] = []
    while frontier:
        waves.append(frontier)
        nxt_l: List[str] = []
        for u in frontier:
            for w in succs[u]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    nxt_l.append(w)
        frontier = sorted(nxt_l)

    return {
        "cyclic_sccs": cyclic_sccs,
        "cyclic_nodes": cyclic_nodes,
        "fwd_edges": fwd_edges,
        "hard_edges": hard_edges,
        "relaxed_edges": relaxed_edges,
        "partial_io_relaxed": partial_io_relaxed,
        "waves": waves,
        "conflicts": all_conflicts,
    }
