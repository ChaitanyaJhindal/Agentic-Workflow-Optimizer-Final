"""
Compiler SESE Fusion Barrier Detector & Chain Decomposer (`<= 230L`):
Identifies branching/parallelism barriers, validation/compliance gates,
side-effect purity barriers, retry cycles/HITL checkpoints, and role interference.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from awo.config import run_coro_safely
from awo.ingestion.shared import classify_purity_tri_state
from awo.ir.models import AgentNode, WorkflowGraph
from awo.optimizers.consolidation_models import FusionBarrier
from awo.optimizers.parallel_graph import compute_tarjan_sccs
from awo.providers.base import BaseLLMProvider

_GATE_ROLE_RE = re.compile(
    r"\b(?:compliance\s+audit|audit\s+policy|independent\s+review|final\s+review|"
    r"approval\s+gate|quality\s+gate|verification\s+gate|verify\s+compliance|"
    r"safety\s+checker|security\s+reviewer|critic\s+agent|red[- ]?team)\b",
    re.IGNORECASE,
)
_GENERATOR_RE = re.compile(
    r"\b(?:generator|drafter|proposer|writer|author|synthesizer)\b",
    re.IGNORECASE,
)
_CRITIC_RE = re.compile(
    r"\b(?:critic|adversar|red[- ]?team|auditor|reviewer|verifier)\b",
    re.IGNORECASE,
)
_HITL_KEYS = frozenset({"human_in_the_loop", "interrupt_before", "interrupt_after", "hitl_checkpoint"})


def _is_consolidation_pure(node: AgentNode) -> bool:
    """Block known_impure/mutating nodes and genuinely opaque non-deterministic tools."""
    if not node.pure_computation or node.purity_status == "known_impure":
        return False
    if any((not t.is_pure) or bool(t.side_effects) for t in node.tools):
        return False
    pf = node.metadata.get("parallel_forensics") or {}
    if pf.get("impure_calls"):
        return False
    if node.purity_status == "unknown_opaque" and any(
        classify_purity_tri_state(t.name) == "unknown_opaque" and not t.name.startswith("deterministic_")
        for t in node.tools
    ):
        return False
    return True


def _has_hitl_checkpoint(node: AgentNode) -> bool:
    for k in _HITL_KEYS:
        if node.metadata.get(k):
            return True
    return False


def _is_intrinsic_validation_gate(node: AgentNode) -> bool:
    if node.is_validation_gate:
        return True
    blob = f"{node.prompt.role or ''} {node.prompt.goal or ''} {node.prompt.system_prompt or ''}"
    return bool(_GATE_ROLE_RE.search(blob))


def _has_role_interference(u: AgentNode, v: AgentNode) -> bool:
    u_txt = f"{u.label} {u.prompt.role or ''} {u.prompt.goal or ''}"
    v_txt = f"{v.label} {v.prompt.role or ''} {v.prompt.goal or ''}"
    return bool(_GENERATOR_RE.search(u_txt) and _CRITIC_RE.search(v_txt))


def _jev_classify_gate(llm_provider: BaseLLMProvider, node: AgentNode) -> Optional[bool]:
    if not hasattr(llm_provider, "call_jev"):
        return None
    try:
        state = {
            "goal": str(node.prompt.goal or "")[:240],
            "node_id": node.node_id,
            "outputs": sorted(node.output_fields),
            "role": str(node.prompt.role or node.label)[:120],
            "system_prompt": str(node.prompt.system_prompt or "")[:360],
        }
        q = {
            "is_validation_gate": {
                "question": "Is this node an independent compliance/approval/audit verification gate?",
                "options": ["true", "false"],
            }
        }
        res = run_coro_safely(llm_provider.call_jev(state, q, timeout=10.0))  # type: ignore[attr-defined]
        probs = ((res or {}).get("answers") or {}).get("is_validation_gate", {}).get("probabilities") or {}
        if "true" in probs:
            return float(probs["true"]) >= 0.70
    except Exception:
        return None
    return None


def _jev_classify_interference(llm_provider: BaseLLMProvider, u: AgentNode, v: AgentNode) -> bool:
    if not hasattr(llm_provider, "call_jev"):
        return False
    try:
        state = {
            "upstream": {"node_id": u.node_id, "role": str(u.prompt.role or u.label)[:120]},
            "downstream": {"node_id": v.node_id, "role": str(v.prompt.role or v.label)[:120]},
        }
        q = {
            "adversarial_separation": {
                "question": "Must these two roles stay separated due to generator-vs-critic independence?",
                "options": ["true", "false"],
            }
        }
        res = run_coro_safely(llm_provider.call_jev(state, q, timeout=10.0))  # type: ignore[attr-defined]
        probs = ((res or {}).get("answers") or {}).get("adversarial_separation", {}).get("probabilities") or {}
        return float(probs.get("true", 0.0)) >= 0.75
    except Exception:
        return False


def detect_fusion_barriers(
    graph: WorkflowGraph,
    *,
    exclude_nodes: Optional[Set[str]] = None,
    llm_provider: Optional[BaseLLMProvider] = None,
    use_jev: bool = False,
) -> Tuple[List[List[str]], List[FusionBarrier]]:
    """Decompose `WorkflowGraph` into barrier-free maximal linear chains."""
    nmap = graph.node_map()
    excl = set(exclude_nodes or set())
    node_ids = [n.node_id for n in graph.nodes]
    _, _, _, cyclic_nodes = compute_tarjan_sccs(node_ids, graph.edges)

    self_loops: Set[str] = {
        e.source_node for e in graph.edges if e.source_node == e.target_node and e.source_node in nmap
    }
    in_deg: Dict[str, int] = {nid: 0 for nid in node_ids}
    out_deg: Dict[str, int] = {nid: 0 for nid in node_ids}
    edge_pairs: Dict[Tuple[str, str], List[str]] = {}
    conditional_edges: Set[Tuple[str, str]] = set()
    parallel_edges: Set[Tuple[str, str]] = set()

    for e in graph.edges:
        if e.edge_kind not in ("data_flow", "control_flow", "parallel_branch"):
            continue
        u, v = e.source_node, e.target_node
        if u not in nmap or v not in nmap or u == v:
            continue
        kinds = edge_pairs.setdefault((u, v), [])
        if e.edge_kind not in kinds:
            kinds.append(e.edge_kind)
            out_deg[u] += 1
            in_deg[v] += 1
        if e.conditional:
            conditional_edges.add((u, v))
        if e.edge_kind == "parallel_branch":
            parallel_edges.add((u, v))

    barriers: List[FusionBarrier] = []
    blocked_nodes: Set[str] = set()

    for u, v in sorted(conditional_edges | parallel_edges):
        barriers.append(
            FusionBarrier(
                edge=[u, v],
                barrier_kind="branch_parallelism",
                reason="Conditional or parallel branch edge blocks fusion.",
            )
        )

    for node in sorted(graph.nodes, key=lambda n: n.node_id):
        nid = node.node_id
        if node.kind in ("deterministic", "tool", "router") or nid in excl:
            blocked_nodes.add(nid)
            barriers.append(
                FusionBarrier(node_id=nid, barrier_kind="non_llm_or_excluded", reason=f"Node '{nid}' is '{node.kind}' or excluded.")
            )
            continue
        if nid in cyclic_nodes or nid in self_loops or _has_hitl_checkpoint(node):
            blocked_nodes.add(nid)
            barriers.append(
                FusionBarrier(node_id=nid, barrier_kind="cycle_or_hitl", reason=f"Node '{nid}' participates in a cycle or HITL checkpoint.")
            )
            continue
        gate_hit = _is_intrinsic_validation_gate(node)
        if not gate_hit and use_jev and llm_provider is not None:
            jev_res = _jev_classify_gate(llm_provider, node)
            if jev_res is True:
                gate_hit = True
        if gate_hit:
            blocked_nodes.add(nid)
            barriers.append(
                FusionBarrier(node_id=nid, barrier_kind="validation_gate", reason=f"Node '{nid}' acts as an independent validation/compliance gate.")
            )
            continue
        if not _is_consolidation_pure(node):
            blocked_nodes.add(nid)
            barriers.append(
                FusionBarrier(node_id=nid, barrier_kind="side_effect_purity", reason=f"Node '{nid}' has impure or opaque side-effect tools.")
            )

    succ: Dict[str, str] = {}
    pred: Dict[str, str] = {}
    for (u, v), kinds in sorted(edge_pairs.items()):
        if "data_flow" not in kinds or (u, v) in conditional_edges or (u, v) in parallel_edges:
            continue
        if u in blocked_nodes or v in blocked_nodes:
            continue
        if out_deg[u] != 1 or in_deg[v] != 1:
            continue
        if _has_role_interference(nmap[u], nmap[v]) or (use_jev and llm_provider is not None and _jev_classify_interference(llm_provider, nmap[u], nmap[v])):
            barriers.append(
                FusionBarrier(edge=[u, v], barrier_kind="role_interference", reason=f"Role separation preserved between '{u}' and '{v}'.")
            )
            continue
        succ[u] = v
        pred[v] = u

    chains: List[List[str]] = []
    visited: Set[str] = set()
    heads = sorted(u for u in succ if u not in pred)
    for head in heads:
        cur = head
        chain = [cur]
        while cur in succ and succ[cur] not in chain:
            cur = succ[cur]
            chain.append(cur)
        if len(chain) >= 2:
            chains.append(chain)
            visited.update(chain)
    return chains, barriers
