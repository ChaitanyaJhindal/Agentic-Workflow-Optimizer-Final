"""
Polyglot AST & Control-Flow Forensics (Zero Framework Bias).
Extracts code guards (Pydantic/Zod/JSON Schema/try-except), memory/compactor bounds,
provider cache wiring, dynamic-before-static prefix breakpoints, retry loops,
router blindness, brittle exhaustion fallbacks, and imperative prompt rules.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.ingestion.shared import LLM_CALL_METHODS, call_dotted_name, extract_subscript_reads, safe_str
from awo.ir.models import AgentNode, DataEdge

_IMPERATIVE_SENT_RE = re.compile(r"\b(?:MUST|NEVER|ALWAYS|DO\s+NOT|ONLY)\b")
_COMPACTOR_KEYS = frozenset({
    "max_turns", "window_size", "max_history", "history_limit",
    "trigger_tokens", "compaction_tokens", "budget_tokens", "token_budget", "max_context_tokens",
})
_ROOT_INPUT_KEYS = frozenset({
    "user_input", "query", "prompt", "question", "messages", "request", "input",
    "raw_input", "user_query", "user_message", "task", "payload",
})
_BRITTLE_ENGLISH_WORDS = frozenset({
    "sorry", "unable", "cannot", "can't", "failed", "apologize", "apologies", "error occurred", "could not",
})
_TS_ZOD_OBJ_RE = re.compile(r"(?:const|type)\s+([A-Za-z0-9_]+)\s*=\s*z\.object\(\s*\{([\s\S]{1,800}?)\}\s*\)", re.MULTILINE)
_TS_ZOD_FIELD_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*z\.")
_TS_ZOD_ENUM_RE = re.compile(r"z\.(?:enum|literal)\(\s*(?:\[([^\]]+)\]|['\"]([^'\"]+)['\"])")
_TS_TMPL_BREAK_RE = re.compile(r"`\s*\$\{([^}]+)\}([\s\S]{40,})`")


def _extract_imperative_rules(text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    rules: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for raw_line in re.split(r"(?<=[\.\!\?])\s+|\n+", text):
        sent = raw_line.strip()
        if len(sent) < 12 or sent in seen:
            continue
        markers = _IMPERATIVE_SENT_RE.findall(sent)
        if not markers:
            continue
        seen.add(sent)
        terms = sorted({w.lower() for w in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", sent)})
        rules.append({"sentence": sent, "markers": sorted(set(markers)), "terms": terms[:24]})
    return rules


def _analyze_joined_str(node: ast.JoinedStr, file_rel: str) -> Optional[Dict[str, Any]]:
    seen_dyn: Optional[str] = None
    tail_static = 0
    for part in node.values:
        if isinstance(part, ast.FormattedValue):
            if seen_dyn is None:
                try:
                    seen_dyn = ast.unparse(part.value)
                except Exception:
                    seen_dyn = "dynamic_expr"
        elif isinstance(part, ast.Constant) and isinstance(part.value, str) and seen_dyn is not None:
            tail_static += len(part.value.strip())
    if seen_dyn is not None and tail_static >= 40:
        return {"location": f"{file_rel}:{node.lineno}", "expr": seen_dyn}
    return None


def _analyze_binop_add(node: ast.BinOp, file_rel: str) -> Optional[Dict[str, Any]]:
    if not isinstance(node.op, ast.Add):
        return None
    has_dyn = isinstance(node.left, (ast.JoinedStr, ast.Call, ast.Name))
    right_len = len(node.right.value.strip()) if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str) else 0
    if has_dyn and right_len >= 40:
        try:
            expr = ast.unparse(node.left)[:50]
        except Exception:
            expr = "dynamic_prefix"
        return {"location": f"{file_rel}:{node.lineno}", "expr": expr}
    return None


def _analyze_python_source(src: str, file_rel: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "guards": [],
        "compactor_constants": {},
        "cache_control_wired": False,
        "prefix_breakpoints": [],
        "retry_loop_fns": set(),
        "brittle_fallbacks": [],
        "router_edges": [],
        "fn_reads_root_input": {},
        "fn_rules": {},
    }
    try:
        tree = ast.parse(src, filename=file_rel)
    except Exception:
        return out

    low_src = src.lower()
    if any(tok in low_src for tok in ("cache_control", "prompt_cache_key", "cached_content")):
        out["cache_control_wired"] = True

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = [call_dotted_name(b) for b in node.bases]
            if any("BaseModel" in b or "TypedDict" in b or "Schema" in b for b in bases):
                fields: List[str] = []
                literals: List[str] = []
                has_validator = False
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        fields.append(stmt.target.id)
                        ann_txt = call_dotted_name(stmt.annotation)
                        for m in re.findall(r"['\"]([A-Za-z0-9_\- ]{2,40})['\"]", ann_txt):
                            literals.append(m)
                    elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        decs = [call_dotted_name(d) for d in stmt.decorator_list]
                        if any("validator" in d for d in decs):
                            has_validator = True
                kind = "pydantic_validator" if has_validator else "pydantic_model"
                out["guards"].append({
                    "guard_kind": kind,
                    "name": node.name,
                    "source_file": file_rel,
                    "line_number": node.lineno,
                    "enforced_fields": sorted(set(fields)),
                    "enforced_literals": sorted(set(literals)),
                    "summary": f"{kind} {node.name} fields={sorted(set(fields))[:10]} literals={sorted(set(literals))[:8]}",
                })
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            k = node.targets[0].id.lower()
            if k in _COMPACTOR_KEYS and isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                out["compactor_constants"][k] = int(node.value.value)
        elif isinstance(node, ast.keyword) and node.arg:
            kl = node.arg.lower()
            if kl in _COMPACTOR_KEYS and isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                out["compactor_constants"][kl] = int(node.value.value)
            elif kl == "response_format":
                rf_txt = call_dotted_name(node.value)
                out["guards"].append({
                    "guard_kind": "json_schema_response_format",
                    "name": rf_txt[:40] or "response_format",
                    "source_file": file_rel,
                    "line_number": getattr(node.value, "lineno", 1),
                    "enforced_fields": [],
                    "enforced_literals": [],
                    "summary": f"response_format={rf_txt[:120]}",
                })
        elif isinstance(node, ast.JoinedStr):
            bp = _analyze_joined_str(node, file_rel)
            if bp:
                out["prefix_breakpoints"].append(bp)
        elif isinstance(node, ast.BinOp):
            bp = _analyze_binop_add(node, file_rel)
            if bp:
                out["prefix_breakpoints"].append(bp)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_conditional_edges":
            if len(node.args) >= 3 and isinstance(node.args[2], ast.Dict):
                src_n = safe_str(node.args[0])
                router_n = call_dotted_name(node.args[1]).split(".")[-1]
                for v in node.args[2].values:
                    dst_n = safe_str(v)
                    if src_n and dst_n and dst_n != "END":
                        out["router_edges"].append((src_n, dst_n, router_n))

    fn_rules: Dict[str, List[Dict[str, Any]]] = {}
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        fn_str_chunks = [
            sub.value for sub in ast.walk(fn)
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and len(sub.value) >= 12
        ]
        if fn_str_chunks:
            fn_rules[fn.name] = _extract_imperative_rules("\n".join(fn_str_chunks))
        reads = [k.lower() for ks in extract_subscript_reads(fn).values() for k in ks]
        arg_names = [a.arg.lower() for a in fn.args.args]
        attr_reads = [
            sub.attr.lower()
            for sub in ast.walk(fn)
            if isinstance(sub, ast.Attribute)
        ]
        all_reads = set(reads) | set(arg_names) | set(attr_reads)
        out["fn_reads_root_input"][fn.name] = bool(all_reads & _ROOT_INPUT_KEYS)

        for sub in ast.walk(fn):
            if isinstance(sub, ast.Try):
                try_src = ast.unparse(sub)
                if any(tok in try_src for tok in ("json.loads", "model_validate", "parse", "completion", "create")):
                    out["guards"].append({
                        "guard_kind": "try_except_sanitizer",
                        "name": f"{fn.name}_try_except",
                        "source_file": file_rel,
                        "line_number": sub.lineno,
                        "enforced_fields": [],
                        "enforced_literals": [],
                        "summary": f"try/except sanitizer inside {fn.name}() at line {sub.lineno}",
                    })
            elif isinstance(sub, (ast.While, ast.For)):
                for inner in ast.walk(sub):
                    if isinstance(inner, ast.Call):
                        cn = call_dotted_name(inner.func).lower()
                        if any(cn.endswith(m) or m == cn for m in LLM_CALL_METHODS):
                            out["retry_loop_fns"].add(fn.name)
                            break
            elif isinstance(sub, (ast.List, ast.Tuple, ast.Set)):
                str_elts = {
                    elt.value.strip().lower()
                    for elt in sub.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                }
                hits = sorted(str_elts & _BRITTLE_ENGLISH_WORDS)
                if len(hits) >= 2:
                    out["brittle_fallbacks"].append({
                        "fn": fn.name,
                        "location": f"{file_rel}:{sub.lineno}",
                        "phrases": hits,
                    })
    out["fn_rules"] = fn_rules
    return out


def _analyze_ts_source(src: str, file_rel: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "guards": [],
        "compactor_constants": {},
        "cache_control_wired": ("cache_control" in src or "promptCacheKey" in src or "experimental_providerMetadata" in src),
        "prefix_breakpoints": [],
        "retry_loop_fns": set(),
        "brittle_fallbacks": [],
        "router_edges": [],
        "fn_reads_root_input": {},
        "fn_rules": {},
    }
    for m in _TS_ZOD_OBJ_RE.finditer(src):
        schema_name, body = m.group(1), m.group(2)
        fields = _TS_ZOD_FIELD_RE.findall(body)
        enums: List[str] = []
        for em in _TS_ZOD_ENUM_RE.finditer(body):
            raw = em.group(1) or em.group(2) or ""
            enums.extend(re.findall(r"['\"]([^'\"]+)['\"]", raw))
        line_no = src[: m.start()].count("\n") + 1
        out["guards"].append({
            "guard_kind": "zod_schema",
            "name": schema_name,
            "source_file": file_rel,
            "line_number": line_no,
            "enforced_fields": sorted(set(fields)),
            "enforced_literals": sorted(set(enums)),
            "summary": f"zod_schema {schema_name} fields={sorted(set(fields))[:10]} literals={sorted(set(enums))[:8]}",
        })
    if "try {" in src and ("JSON.parse" in src or "parse(" in src):
        out["guards"].append({
            "guard_kind": "try_except_sanitizer",
            "name": "ts_try_catch",
            "source_file": file_rel,
            "line_number": max(1, src[: src.find("try {")].count("\n") + 1),
            "enforced_fields": [],
            "enforced_literals": [],
            "summary": "TS try/catch JSON parser guard",
        })
    for m in _TS_TMPL_BREAK_RE.finditer(src):
        line_no = src[: m.start()].count("\n") + 1
        out["prefix_breakpoints"].append({"location": f"{file_rel}:{line_no}", "expr": m.group(1).strip()[:60]})
    return out


def enrich_graph_with_ast_forensics(
    py_files: List[Path],
    ts_files: List[Path],
    all_nodes: Dict[str, AgentNode],
    all_edges: List[DataEdge],
    base_dir: Path,
) -> None:
    """Populate `AgentNode.metadata['context_forensics']` & annotate router conditions cleanly."""
    file_forensics: Dict[str, Dict[str, Any]] = {}
    all_router_edges: List[Tuple[str, str, str]] = []
    all_fn_root_reads: Dict[str, bool] = {}
    all_fn_rules: Dict[str, List[Dict[str, Any]]] = {}

    for p in py_files:
        rel = str(p.relative_to(base_dir)).replace("\\", "/")
        info = _analyze_python_source(p.read_text(encoding="utf-8", errors="replace"), rel)
        file_forensics[rel] = info
        all_router_edges.extend(info["router_edges"])
        all_fn_root_reads.update(info["fn_reads_root_input"])
        all_fn_rules.update(info.get("fn_rules") or {})

    for p in ts_files:
        rel = str(p.relative_to(base_dir)).replace("\\", "/")
        file_forensics[rel] = _analyze_ts_source(p.read_text(encoding="utf-8", errors="replace"), rel)

    edge_by_pair = {(e.source_node, e.target_node): e for e in all_edges}
    for src_n, dst_n, router_fn in all_router_edges:
        if (src_n, dst_n) in edge_by_pair:
            edge_by_pair[(src_n, dst_n)].condition_expr = router_fn
            edge_by_pair[(src_n, dst_n)].conditional = True
        elif src_n in all_nodes and dst_n in all_nodes:
            de = DataEdge(source_node=src_n, target_node=dst_n, edge_kind="control_flow", conditional=True, condition_expr=router_fn)
            all_edges.append(de)
            edge_by_pair[(src_n, dst_n)] = de

    repo_guards = [g for info in file_forensics.values() for g in info["guards"]]
    for nid, node in all_nodes.items():
        finfo = file_forensics.get(node.source_file, {})
        fn_name = node.label or nid
        reads_root = finfo.get("fn_reads_root_input", {}).get(fn_name, all_fn_root_reads.get(fn_name, True))
        rules = _extract_imperative_rules(f"{node.prompt.system_prompt}\n{node.prompt.goal or ''}")
        if not rules:
            rules = list(finfo.get("fn_rules", {}).get(fn_name) or all_fn_rules.get(fn_name) or [])
        guards = finfo.get("guards") or repo_guards
        node.metadata["context_forensics"] = {
            "guards": guards[:12],
            "compactor_constants": finfo.get("compactor_constants") or {},
            "cache_control_wired": bool(finfo.get("cache_control_wired", False)),
            "prefix_breakpoints": (finfo.get("prefix_breakpoints") or [])[:5],
            "has_retry_loop": fn_name in (finfo.get("retry_loop_fns") or set()) or nid in (finfo.get("retry_loop_fns") or set()),
            "brittle_fallbacks": finfo.get("brittle_fallbacks") or [],
            "reads_root_input": bool(reads_root),
            "imperative_rules": rules[:25],
            "router_reads_root_map": {r: all_fn_root_reads.get(r, True) for _, _, r in all_router_edges},
        }
