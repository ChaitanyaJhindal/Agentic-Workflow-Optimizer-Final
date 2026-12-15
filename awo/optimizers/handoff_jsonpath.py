"""
Engine 6 Helper (`<= 165L`): Nested JSONPath Recursive Def-Use Extraction & Runtime Projection.
Prunes unused sub-fields and `[*]` array attributes inside retained top-level handoff objects.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from awo.ir.models import ExecutionTrace, WorkflowGraph

_DOT_PATH_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\[\*\])?(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")


def extract_jsonpath_weights(payload: Any, prefix: str = "$") -> Dict[str, int]:
    """Recursively compute serialized byte weights for every nested JSONPath leaf."""
    weights: Dict[str, int] = {}
    if isinstance(payload, dict) and payload:
        for k, v in payload.items():
            sub_p = f"{prefix}.{k}"
            for p, w in extract_jsonpath_weights(v, sub_p).items():
                weights[p] = weights.get(p, 0) + w
        return weights
    if isinstance(payload, list) and payload:
        dict_elems = [el for el in payload if isinstance(el, dict) and el]
        if dict_elems:
            for el in dict_elems:
                for p, w in extract_jsonpath_weights(el, f"{prefix}[*]").items():
                    weights[p] = weights.get(p, 0) + w
            return weights
    weights[prefix] = len(json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8"))
    return weights


def infer_consumed_jsonpaths(
    graph: WorkflowGraph,
    start_node: str,
    traces: Optional[Sequence[ExecutionTrace]] = None,
) -> Tuple[Set[str], Set[str]]:
    """Return `(consumed_exact_paths, consumed_leaf_names)` across reachable downstream nodes & final_output."""
    nmap = graph.node_map()
    succs: Dict[str, List[str]] = {n.node_id: [] for n in graph.nodes}
    edge_consumed: Dict[str, List[str]] = {}
    for e in graph.edges:
        succs.setdefault(e.source_node, []).append(e.target_node)
        edge_consumed.setdefault(f"{e.source_node}->{e.target_node}", []).extend(e.fields_consumed)

    visited: Set[str] = set()
    stack = list(succs.get(start_node) or [])
    raw_refs: Set[str] = set()
    for tgt in stack:
        raw_refs.update(edge_consumed.get(f"{start_node}->{tgt}", []))

    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        n = nmap.get(cur)
        if n is not None:
            raw_refs.update(n.input_fields)
            ptxt = f"{n.prompt.system_prompt or ''} {n.prompt.user_prompt_template or ''}"
            raw_refs.update(_DOT_PATH_RE.findall(ptxt))
            raw_refs.update(_IDENT_RE.findall(ptxt))
        for nxt in succs.get(cur) or []:
            if nxt not in visited:
                raw_refs.update(edge_consumed.get(f"{cur}->{nxt}", []))
                stack.append(nxt)

    exact_paths: Set[str] = set()
    leaf_names: Set[str] = set()
    for ref in raw_refs:
        s = str(ref).strip()
        if not s:
            continue
        if "." in s or s.startswith("$."):
            norm = s if s.startswith("$.") else f"$.{s}"
            exact_paths.add(norm)
            leaf_names.add(norm.split(".")[-1].replace("[*]", ""))
        else:
            leaf_names.add(s)

    for tr in (traces or []):
        if tr.final_output is not None:
            for fp in extract_jsonpath_weights(tr.final_output):
                exact_paths.add(fp)
                leaf_names.add(fp.split(".")[-1].replace("[*]", ""))
        for sp in tr.spans:
            if sp.node_id in visited:
                for p_src in (sp.output_payload, sp.tool_calls):
                    if p_src is not None:
                        for fp in extract_jsonpath_weights(p_src):
                            exact_paths.add(fp)
                            leaf_names.add(fp.split(".")[-1].replace("[*]", ""))
    return exact_paths, leaf_names


def project_payload_by_jsonpaths(payload: Any, retained_paths: Sequence[str], _prefix: str = "$") -> Any:
    """Deterministic runtime JSONPath payload projector keeping retained nested paths & `[*]` array fields."""
    norm_paths = {p if p.startswith("$") else f"$.{p}" for p in retained_paths if str(p).strip()}
    if not norm_paths:
        return payload
    if isinstance(payload, dict):
        out: Dict[str, Any] = {}
        for k, v in payload.items():
            sub_p = f"{_prefix}.{k}"
            if sub_p in norm_paths or any(rp.startswith(f"{_prefix}.") and _prefix == rp for rp in norm_paths):
                out[k] = v
            elif any(rp == sub_p or rp.startswith(f"{sub_p}.") or rp.startswith(f"{sub_p}[*]") or sub_p.startswith(f"{rp}.") for rp in norm_paths):
                if isinstance(v, (dict, list)) and any(rp.startswith(f"{sub_p}.") or rp.startswith(f"{sub_p}[*]") for rp in norm_paths):
                    out[k] = project_payload_by_jsonpaths(v, list(norm_paths), _prefix=sub_p)
                else:
                    out[k] = v
        return out
    if isinstance(payload, list):
        arr_p = f"{_prefix}[*]"
        if any(rp.startswith(f"{arr_p}.") or rp == arr_p for rp in norm_paths):
            return [
                project_payload_by_jsonpaths(el, list(norm_paths), _prefix=arr_p) if isinstance(el, (dict, list)) else el
                for el in payload
            ]
        return payload
    return payload


def find_nested_prunable_paths(
    prod_id: str,
    retained_top_keys: Sequence[str],
    traces: Sequence[ExecutionTrace],
    consumed_paths: Set[str],
    consumed_leaves: Set[str],
    *,
    min_prunable_bytes: int = 256,
) -> Tuple[List[str], List[str], int]:
    """Identify heavy unreferenced nested paths inside retained top-level dicts/lists with referenced siblings."""
    agg_weights: Dict[str, int] = {}
    sample_count = 0
    for tr in traces:
        for sp in tr.spans:
            if sp.node_id == prod_id and isinstance(sp.output_payload, dict):
                sample_count += 1
                sub_dict = {k: sp.output_payload[k] for k in retained_top_keys if k in sp.output_payload}
                for p, w in extract_jsonpath_weights(sub_dict).items():
                    if p.count(".") >= 2 or "[*]." in p:
                        agg_weights[p] = agg_weights.get(p, 0) + w
    if not agg_weights or sample_count == 0:
        return [], [], 0

    avg_w = {p: int(w / sample_count) for p, w in agg_weights.items()}
    by_root: Dict[str, List[str]] = {}
    for p in avg_w:
        root = p.split(".")[1].split("[*]")[0]
        by_root.setdefault(root, []).append(p)

    retained_nested: List[str] = []
    pruned_nested: List[str] = []
    pruned_bytes = 0
    for _root, paths in sorted(by_root.items()):
        if len(paths) < 2:
            continue
        used: List[str] = []
        unused: List[str] = []
        for p in sorted(paths):
            leaf = p.split(".")[-1].replace("[*]", "")
            if p in consumed_paths or any(cp.startswith(f"{p}.") for cp in consumed_paths) or leaf in consumed_leaves:
                used.append(p)
            else:
                unused.append(p)
        if used and unused:
            retained_nested.extend(used)
            pruned_nested.extend(unused)
            pruned_bytes += sum(avg_w[p] for p in unused)

    if pruned_bytes < min_prunable_bytes:
        return [], [], 0
    return retained_nested, pruned_nested, pruned_bytes
