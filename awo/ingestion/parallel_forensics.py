"""
Polyglot Parallelism & Shared-State AST Forensics (`<= 350L`).
Distinguishes local dict returns from shared mutable state writes, extracts LangGraph
Annotated reducers, wires Google ADK sub_agents, resolves 3-state purity, and attaches
intra-node concurrency findings from `intra_node_forensics.py`.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from awo.ingestion.intra_node_forensics import scan_intra_node_python
from awo.ingestion.shared import LLM_CALL_METHODS, call_dotted_name, classify_purity_tri_state, safe_str
from awo.ir.models import AgentNode, DataEdge, ToolSpec

_SAFE_PY_BUILTINS = frozenset({
    "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple", "sorted",
    "min", "max", "sum", "round", "enumerate", "zip", "range", "isinstance", "any",
    "all", "abs", "type", "repr", "next", "iter", "getattr", "hasattr", "print",
})
_SAFE_ATTR_CALLS = frozenset({
    "get", "items", "keys", "values", "strip", "lstrip", "rstrip", "lower", "upper",
    "split", "join", "replace", "format", "startswith", "endswith", "append", "extend",
    "json", "loads", "dumps", "compile", "search", "match", "findall", "sub", "now",
    "utcnow", "isoformat", "model_dump", "dict", "copy", "add_node", "add_edge",
    "add_conditional_edges", "gather", "create_task", "wait_for",
})
_STATE_PARAM_NAMES = frozenset({"state", "ctx", "context", "stage_evidence", "memory", "shared"})


_FRAMEWORK_CTORS = frozenset({
    "agent", "task", "crew", "openai", "asyncopenai", "groq", "asyncgroq",
    "stategraph", "anthropic", "asyncanthropic", "sequentialagent", "parallelagent", "loopagent",
})


def _open_mode_is_write(call_node: ast.Call) -> bool:
    mode = "r"
    if len(call_node.args) >= 2:
        mode = str(safe_str(call_node.args[1]) or "r")
    else:
        for kw in call_node.keywords:
            if kw.arg == "mode":
                mode = str(safe_str(kw.value) or "r")
                break
    return any(ch in mode.lower() for ch in ("w", "a", "x", "+"))


def _extract_state_reducers(tree: ast.Module) -> Dict[str, str]:
    reducers: Dict[str, str] = {}
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        for stmt in cls.body:
            if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                continue
            ann = stmt.annotation
            if isinstance(ann, ast.Subscript) and "Annotated" in call_dotted_name(ann.value):
                elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else []
                if len(elts) >= 2:
                    reducers[stmt.target.id] = call_dotted_name(elts[-1]) or "custom_reducer"
    return reducers


def _analyze_fn_state_and_purity(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> Dict[str, Any]:
    arg_names = {a.arg for a in fn.args.args}
    state_params = arg_names & _STATE_PARAM_NAMES
    direct_writes: Set[str] = set()
    direct_reads: Set[str] = set()
    has_shared = False
    opaque_calls: List[str] = []
    impure_calls: List[str] = []

    for sub in ast.walk(fn):
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            has_shared = True
            direct_writes.update(sub.names)
        elif isinstance(sub, (ast.Assign, ast.AugAssign)):
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            for tgt in targets:
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    if tgt.value.id in arg_names or tgt.value.id in _STATE_PARAM_NAMES:
                        has_shared = True
                        direct_writes.add(safe_str(tgt.slice) or tgt.value.id)
                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                    if tgt.value.id == "self" or tgt.value.id in arg_names:
                        has_shared = True
                        direct_writes.add(tgt.attr)
        elif isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in state_params:
            k = safe_str(sub.slice)
            if k:
                direct_reads.add(k)
        elif isinstance(sub, ast.Call):
            cname = call_dotted_name(sub.func)
            low = cname.lower()
            tail = low.split(".")[-1]
            if isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                if sub.func.value.id in state_params and tail in ("update", "setdefault", "append", "pop", "clear"):
                    has_shared = True
                    direct_writes.add(sub.func.value.id)
            if any(low.endswith(m) or low == m for m in LLM_CALL_METHODS) or "http_llm" in low:
                continue
            if tail in _SAFE_PY_BUILTINS or tail in _SAFE_ATTR_CALLS:
                continue
            if tail == "open":
                if _open_mode_is_write(sub) and "open_write" not in impure_calls:
                    impure_calls.append("open_write")
                continue
            if tail in _FRAMEWORK_CTORS:
                continue
            tri = classify_purity_tri_state(cname)
            if tri == "known_impure" and cname not in impure_calls:
                impure_calls.append(cname)
            elif tri == "unknown_opaque" and cname not in opaque_calls:
                opaque_calls.append(cname)

    return {
        "io_inspected": True,
        "has_shared_state": has_shared,
        "shared_state_writes": sorted(direct_writes),
        "shared_state_reads": sorted(direct_reads),
        "impure_calls": impure_calls,
        "opaque_calls": opaque_calls,
    }


def _scan_adk_edges(tree: ast.Module, nodes_by_id: Dict[str, AgentNode], all_edges: List[DataEdge]) -> None:
    var_to_nid: Dict[str, str] = {}
    call_to_nid: Dict[int, str] = {}
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            v = stmt.targets[0].id
            if v in nodes_by_id:
                var_to_nid[v] = v
            elif isinstance(stmt.value, ast.Call):
                kws = {kw.arg: kw.value for kw in stmt.value.keywords if kw.arg}
                nm = safe_str(kws.get("name"))
                if nm and nm in nodes_by_id:
                    var_to_nid[v] = nm
            if isinstance(stmt.value, ast.Call) and v in var_to_nid:
                call_to_nid[id(stmt.value)] = var_to_nid[v]

    container_ids: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = call_dotted_name(node.func)
        kws = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        sub_elt = kws.get("sub_agents")
        if cname.endswith(("SequentialAgent", "ParallelAgent", "LoopAgent")) and isinstance(sub_elt, (ast.List, ast.Tuple)):
            subs = [var_to_nid.get(call_dotted_name(e), call_dotted_name(e)) for e in sub_elt.elts]
            subs = [s for s in subs if s in nodes_by_id]
            cid = call_to_nid.get(id(node)) or safe_str(kws.get("name"))
            if cid and cid in nodes_by_id and subs and not (nodes_by_id[cid].prompt.system_prompt or "").strip():
                container_ids.add(cid)
            if cname.endswith("ParallelAgent"):
                for s in subs:
                    nodes_by_id[s].metadata.setdefault("parallel_forensics", {})["adk_parallel_group"] = subs
                if len(subs) >= 2:
                    for s in subs[1:]:
                        all_edges.append(DataEdge(source_node=subs[0], target_node=s, edge_kind="parallel_branch", conditional=False))
            elif len(subs) >= 2:
                for a, b in zip(subs, subs[1:]):
                    all_edges.append(DataEdge(source_node=a, target_node=b, edge_kind="control_flow", conditional=False))
                if cname.endswith("LoopAgent"):
                    all_edges.append(DataEdge(source_node=subs[-1], target_node=subs[0], edge_kind="control_flow", conditional=True))

    if container_ids:
        for cid in container_ids:
            nodes_by_id.pop(cid, None)
        all_edges[:] = [e for e in all_edges if e.source_node not in container_ids and e.target_node not in container_ids]


def enrich_graph_with_parallel_forensics(
    py_files: List[Path],
    ts_files: List[Path],
    prompt_files: List[Path],
    all_nodes: Dict[str, AgentNode],
    all_edges: List[DataEdge],
    base_dir: Path,
) -> None:
    """Populate `parallel_forensics`, 3-state purity, reducers, write sets, ADK edges & intra-node patterns."""
    del prompt_files
    file_fn_info: Dict[Tuple[str, str], Dict[str, Any]] = {}
    repo_reducers: Dict[str, str] = {}
    intra_by_node: Dict[str, List[Dict[str, Any]]] = {}

    for p in py_files:
        rel = str(p.relative_to(base_dir)).replace("\\", "/")
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
        except Exception:
            continue
        repo_reducers.update(_extract_state_reducers(tree))
        _scan_adk_edges(tree, all_nodes, all_edges)
        existing_pairs = {(e.source_node, e.target_node) for e in all_edges}

        fn_defs: List[Tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = [
            (n.name, n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            for m in cls.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_defs.append((f"{cls.name}.{m.name}", m))
        matching_nodes = [n for n in all_nodes.values() if n.source_file == rel]
        fallback_nid = matching_nodes[0].node_id if matching_nodes else ""

        for fn_key, fn in fn_defs:
            info = _analyze_fn_state_and_purity(fn)
            file_fn_info[(rel, fn_key)] = info
            file_fn_info.setdefault((rel, fn.name), info)
            owner = next(
                (n.node_id for n in matching_nodes if n.label in (fn.name, fn_key) or n.node_id in (fn.name, fn_key)),
                fallback_nid,
            )
            if owner:
                intra_by_node.setdefault(owner, []).extend(scan_intra_node_python(fn, rel, owner))
            fn_src = ast.unparse(fn)
            if "gather" not in fn_src and "TaskGroup" not in fn_src:
                seq_called: List[str] = []
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Call):
                        tail = call_dotted_name(sub.func).split(".")[-1]
                        mapped = next((n.node_id for n in all_nodes.values() if n.label == tail or n.node_id == tail), None)
                        if mapped and mapped != owner and mapped not in seq_called:
                            seq_called.append(mapped)
                for a, b in zip(seq_called, seq_called[1:]):
                    if (a, b) not in existing_pairs and (b, a) not in existing_pairs:
                        all_edges.append(DataEdge(source_node=a, target_node=b, edge_kind="observed_execution_order"))
                        existing_pairs.add((a, b))

    for ts_p in ts_files:
        rel = str(ts_p.relative_to(base_dir)).replace("\\", "/")
        src = ts_p.read_text(encoding="utf-8", errors="replace")
        for n in all_nodes.values():
            if n.source_file != rel:
                continue
            if "for (" in src or "for await (" in src:
                m = re.search(r"(?:await\s+)?([a-zA-Z0-9_\.]*(?:generateText|fetch|chat\.completions\.create))", src)
                if m:
                    intra_by_node.setdefault(n.node_id, []).append({
                        "finding_id": f"intra_ts_{n.node_id}", "node_id": n.node_id,
                        "pattern_type": "sequential_for_loop", "source_file": rel,
                        "start_line": n.start_line, "end_line": n.end_line,
                        "call_names": [m.group(1)], "bounded_max_concurrency": 5,
                        "estimated_saved_ms": 600.0, "confidence": 0.80,
                        "rationale": "TS sequential loop with external AI/HTTP call can use bounded Promise concurrency.",
                    })

    for nid, node in all_nodes.items():
        finfo = file_fn_info.get((node.source_file, node.label or nid)) or file_fn_info.get((node.source_file, nid)) or {}
        if repo_reducers:
            node.state_reducers.update({
                k: v for k, v in repo_reducers.items()
                if k in node.output_fields or k in finfo.get("shared_state_writes", []) or node.framework == "langgraph"
            })
        if finfo.get("shared_state_writes"):
            node.write_fields = sorted(set(node.write_fields) | set(finfo["shared_state_writes"]))
        for imp in finfo.get("impure_calls") or []:
            if not any(t.name == imp for t in node.tools):
                node.tools.append(ToolSpec(name=imp, is_pure=False, side_effects=[imp]))
        for opq in finfo.get("opaque_calls") or []:
            if not any(t.name == opq for t in node.tools):
                node.tools.append(ToolSpec(name=opq, is_pure=True, side_effects=[]))

        tri = node.purity_status
        if tri is None:
            if not node.pure_computation or any(not t.is_pure for t in node.tools) or finfo.get("impure_calls"):
                tri = "known_impure"
                node.pure_computation = False
            elif finfo.get("opaque_calls") or any(classify_purity_tri_state(t.name) == "unknown_opaque" for t in node.tools):
                tri = "unknown_opaque"
            elif finfo.get("io_inspected"):
                tri = "verified_pure"
        node.purity_status = tri

        pf = node.metadata.setdefault("parallel_forensics", {})
        pf.update({
            "io_inspected": bool(finfo.get("io_inspected", pf.get("io_inspected", False))),
            "has_shared_state": bool(finfo.get("has_shared_state", False) or node.framework == "langgraph" or bool(node.write_fields)),
            "shared_state_writes": list(finfo.get("shared_state_writes") or []),
            "shared_state_reads": list(finfo.get("shared_state_reads") or []),
            "purity_hint": tri or "unknown_opaque",
            "intra_node": intra_by_node.get(nid, [])[:12],
        })
