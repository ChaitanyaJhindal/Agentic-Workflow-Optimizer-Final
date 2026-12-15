"""
Intra-Node Concurrency Forensics (`<= 350L`, PopPy / Teola Style).
Detects sequential loops, adjacent independent I/O/LLM calls, trailing
post-response blocking offload sites, and nested thread/process pool explosions.
"""

from __future__ import annotations

import ast
import hashlib
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.ingestion.shared import LLM_CALL_METHODS, call_dotted_name, classify_purity_tri_state

_SAFE_PY_BUILTINS = frozenset({
    "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple", "sorted",
    "min", "max", "sum", "round", "enumerate", "zip", "range", "isinstance", "any",
    "all", "abs", "type", "repr", "next", "iter", "getattr", "hasattr", "print",
})
_BG_OFFLOAD_HINTS = (
    "log", "audit", "metric", "telemetry", "trace", "notify", "webhook",
    "analytics", "emit", "summarize", "flush", "record", "slack",
)
_IO_CALL_HINTS = (
    "fetch", "retrieve", "search", "query", "lookup", "get", "post", "request",
    "invoke", "ainvoke", "completion", "generate", "chat", "embed", "load", "read",
)


_HTTP_CLIENT_HINTS = (
    "requests", "httpx", "aiohttp", "client", "session", "http", "api",
    "web", "url", "rest", "fetch", "db", "redis", "cache", "s3", "storage",
)


def _names_in_node(node: ast.AST) -> Set[str]:
    return {s.id for s in ast.walk(node) if isinstance(s, ast.Name)}


def _assigned_names_in_stmt(stmt: ast.AST) -> Set[str]:
    out: Set[str] = set()
    for sub in ast.walk(stmt):
        if isinstance(sub, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            tgts = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            for t in tgts:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        out.add(n.id)
    return out


def _has_loop_carried_dependency(loop_node: ast.For | ast.AsyncFor) -> bool:
    """Detect variables read before assignment or updated in-place across loop iterations."""
    target_vars = _names_in_node(loop_node.target)
    all_assigned: Set[str] = set()
    for st in loop_node.body:
        all_assigned.update(_assigned_names_in_stmt(st))
    all_assigned -= target_vars
    if not all_assigned:
        return False

    for inner in ast.walk(loop_node):
        if isinstance(inner, ast.AugAssign) and isinstance(inner.target, ast.Name):
            if inner.target.id not in target_vars:
                return True

    def_before_use: Set[str] = set()
    for st in loop_node.body:
        if isinstance(st, (ast.Assign, ast.AnnAssign)) and st.value is not None:
            rhs_reads = _names_in_node(st.value)
            if (rhs_reads & all_assigned) - def_before_use:
                return True
            def_before_use.update(_assigned_names_in_stmt(st) - target_vars)
        else:
            st_assigned = _assigned_names_in_stmt(st) - target_vars
            st_reads = _names_in_node(st) - st_assigned
            if (st_reads & all_assigned) - def_before_use:
                return True
            if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and st_assigned & _names_in_node(getattr(st, "value", st)):
                return True
    return False


def _is_io_or_llm_call(call_node: ast.Call, *, awaited: bool = False) -> Tuple[bool, str]:
    cname = call_dotted_name(call_node.func)
    low = cname.lower()
    if any(low.endswith(m) or low == m for m in LLM_CALL_METHODS):
        return True, cname
    tail = low.split(".")[-1]
    if tail in _SAFE_PY_BUILTINS or tail in {"append", "extend", "strip", "split", "join", "items", "keys", "values"}:
        return False, cname
    if isinstance(call_node.func, ast.Attribute) and call_node.func.attr in ("get", "post", "put", "delete", "patch"):
        recv = low.rsplit(".", 1)[0]
        if awaited or any(h in recv for h in _HTTP_CLIENT_HINTS):
            return True, cname
        return False, cname
    if awaited:
        return True, cname
    if any(h in tail for h in _IO_CALL_HINTS) or any(h in low for h in ("client.", "requests.", "httpx.", "db.", "vector.", "http.")):
        return True, cname
    return False, cname


def scan_intra_node_python(fn: ast.FunctionDef | ast.AsyncFunctionDef, rel: str, owner_nid: str) -> List[Dict[str, Any]]:
    """Extract sequential loops, adjacent independent I/O, background offloads, and nested pools."""
    findings: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    def _emit(ptype: str, node: ast.AST, calls: List[str], rationale: str, **extra: Any) -> None:
        raw_k = f"{owner_nid}:{ptype}:{getattr(node, 'lineno', 0)}:{','.join(calls)}"
        fid = f"intra_{hashlib.sha1(raw_k.encode()).hexdigest()[:10]}"
        if fid in seen_ids:
            return
        seen_ids.add(fid)
        findings.append({
            "finding_id": fid, "node_id": owner_nid, "pattern_type": ptype,
            "source_file": rel, "start_line": getattr(node, "lineno", 1),
            "end_line": getattr(node, "end_lineno", getattr(node, "lineno", 1)),
            "call_names": calls[:6], "bounded_max_concurrency": 5, "rationale": rationale, **extra,
        })

    is_async_fn = isinstance(fn, ast.AsyncFunctionDef)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call) and call_dotted_name(sub.func).endswith(("ThreadPoolExecutor", "ProcessPoolExecutor")):
            nested = is_async_fn or any(
                isinstance(o, (ast.For, ast.AsyncFor)) and any(x is sub for x in ast.walk(o))
                for o in ast.walk(fn)
            )
            if nested:
                _emit(
                    "nested_pool_explosion", sub, [call_dotted_name(sub.func)],
                    f"Executor pool inside {'async def' if is_async_fn else 'loop'} risks thread/GIL contention; flatten to single asyncio.Semaphore(5).",
                    confidence=0.86, estimated_saved_ms=150.0,
                )

    for sub in ast.walk(fn):
        if not isinstance(sub, (ast.For, ast.AsyncFor)) or not isinstance(sub.target, ast.Name):
            continue
        awaited_calls = {id(inner.value) for inner in ast.walk(sub) if isinstance(inner, ast.Await) and isinstance(inner.value, ast.Call)}
        calls_in_loop: List[str] = []
        loop_impure = False
        has_loop_dep = _has_loop_carried_dependency(sub)
        for inner in ast.walk(sub):
            if isinstance(inner, ast.Call):
                is_io, cn = _is_io_or_llm_call(inner, awaited=(id(inner) in awaited_calls))
                if is_io:
                    calls_in_loop.append(cn)
                    low_cn = cn.lower()
                    is_llm_sdk = any(
                        low_cn.endswith(m) or low_cn == m for m in LLM_CALL_METHODS
                    )
                    if not is_llm_sdk and classify_purity_tri_state(cn) == "known_impure":
                        loop_impure = True
        if calls_in_loop and not has_loop_dep and not loop_impure:
            iter_txt = call_dotted_name(sub.iter)[:60]
            _emit(
                "sequential_for_loop", sub, sorted(set(calls_in_loop)),
                f"Sequential loop over `{iter_txt}` invokes {sorted(set(calls_in_loop))} without cross-iteration dependencies; batch via asyncio.Semaphore(5).",
                loop_var=sub.target.id, iterable_expr=iter_txt, confidence=0.85, estimated_saved_ms=900.0,
            )

    ret_vars: Set[str] = set()
    for s in ast.walk(fn):
        if isinstance(s, ast.Return) and s.value is not None:
            ret_vars.update(_names_in_node(s.value))

    io_run: List[Tuple[ast.stmt, str, Set[str], Set[str]]] = []

    def _flush_io_run() -> None:
        if len(io_run) >= 2:
            indep_calls: List[str] = []
            written_so_far: Set[str] = set()
            read_so_far: Set[str] = set()
            first_stmt = io_run[0][0]
            for _, cn, writes, reads in io_run:
                if (written_so_far & reads) or (written_so_far & writes) or (read_so_far & writes):
                    break
                indep_calls.append(cn)
                written_so_far.update(writes)
                read_so_far.update(reads)
            if len(indep_calls) >= 2:
                _emit(
                    "adjacent_independent_io", first_stmt, indep_calls,
                    f"Adjacent independent calls {indep_calls} share no local RAW/WAR/WAW variables and can execute concurrently.",
                    confidence=0.84, estimated_saved_ms=350.0 * (len(indep_calls) - 1),
                )
        io_run.clear()

    body = fn.body
    for idx, stmt in enumerate(body):
        call_node: Optional[ast.Call] = None
        is_awaited = False
        writes: Set[str] = set()
        reads: Set[str] = set()
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            writes.add(stmt.targets[0].id)
            is_awaited = isinstance(stmt.value, ast.Await)
            val = stmt.value.value if is_awaited else stmt.value
            if isinstance(val, ast.Call):
                call_node, reads = val, _names_in_node(val)
        elif isinstance(stmt, ast.Expr):
            is_awaited = isinstance(stmt.value, ast.Await)
            val = stmt.value.value if is_awaited else stmt.value
            if isinstance(val, ast.Call):
                call_node, reads = val, _names_in_node(val)

        if call_node is not None:
            cn = call_dotted_name(call_node.func)
            tail = cn.lower().split(".")[-1]
            near_tail = idx >= max(0, len(body) - 3) and idx < len(body) - 1 and isinstance(body[-1], ast.Return)
            if near_tail and any(h in tail for h in _BG_OFFLOAD_HINTS) and not (writes & ret_vars):
                _emit(
                    "background_offload", stmt, [cn],
                    f"Blocking post-work call `{cn}` runs before return while unused in the response; offload to background task.",
                    confidence=0.88, estimated_saved_ms=250.0,
                )
            is_io, _ = _is_io_or_llm_call(call_node, awaited=is_awaited)
            if is_io:
                io_run.append((stmt, cn, writes, reads))
                continue
        _flush_io_run()
    _flush_io_run()
    return findings
