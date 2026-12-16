"""
Schema-Agnostic Trace Collector & Trace-Only WorkflowGraph Synthesizer:
Handles arbitrary JSON, JSONL/NDJSON, CSV files, or folders of mixed traces without
requiring fixed directory conventions or vendor telemetry schemas.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from awo.indexing.context_index import extract_span_context_fields
from awo.ingestion.shared import SKIP_DIRS, build_prompt_template, infer_provider, is_validation_name
from awo.ingestion.timestamp_utils import resolve_span_interval_ns
from awo.ir.models import AgentNode, DataEdge, ExecutionTrace, ModelConfig, SpanRecord, WorkflowGraph
from awo.providers.base import estimate_cost_usd


def _pick(row: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return default


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val)) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _extract_prompt_str(row: Dict[str, Any]) -> str:
    raw = _pick(row, "prompt_text", "system_prompt", "prompt", "input", "query", "user_prompt")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, ensure_ascii=False, default=str)[:16000]
    msgs = row.get("messages")
    if isinstance(msgs, list):
        parts = [str(m.get("content") or "") for m in msgs if isinstance(m, dict)]
        return "\n".join(p for p in parts if p)[:16000]
    return ""


def _parse_generic_row(row: Dict[str, Any], idx: int, default_wf: str) -> Tuple[str, str, SpanRecord, str, Any]:
    tid = str(_pick(row, "trace_id", "run_id", "request_id", "session_id", "id", default=f"trace_{idx}"))
    wf = str(_pick(row, "workflow_id", "service_name", "workflow_name", default=default_wf))
    nid = str(_pick(row, "node_id", "agent_id", "agent", "agent_name", "step", "span_name", "name", "operation", default="llm_step"))
    sid = str(_pick(row, "span_id", default=f"{tid}_s{idx}"))
    parent_sid = _pick(row, "parent_span_id", "parent_id")

    model_id = str(_pick(row, "model_id", "model", "llm_model", "model_name", default=""))
    provider = str(_pick(row, "provider", "llm_provider", default="")) or (infer_provider(set(), model_id) if model_id else "")

    lat_ms = _to_float(_pick(row, "latency_ms", "duration_ms", "elapsed_ms"), default=-1.0)
    if lat_ms < 0:
        lat_s = _to_float(_pick(row, "duration_seconds", "elapsed_seconds", "latency_s", "duration"), default=0.0)
        lat_ms = max(0.0, lat_s * 1000.0)

    p_tok = _to_int(_pick(row, "prompt_tokens", "input_tokens", "tokens_in", "prompt_tok"))
    c_tok = _to_int(_pick(row, "completion_tokens", "output_tokens", "tokens_out", "completion_tok"))
    t_tok = _to_int(_pick(row, "total_tokens", "tokens"), default=(p_tok + c_tok))
    cached_tok = _to_int(_pick(row, "cached_tokens", "cache_read_input_tokens"))

    usage_obj = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    cost = _to_float(_pick(row, "cost_usd", "cost", "estimated_cost_usd", "billed_cost_usd"), default=-1.0)
    if cost < 0 and "cost" in usage_obj:
        cost = _to_float(usage_obj.get("cost"), default=-1.0)
    if cost < 0 and (p_tok or c_tok):
        cost = estimate_cost_usd(model_id or "openai/gpt-oss-120b", p_tok, c_tok, cached_tokens=cached_tok)
    cost = max(0.0, cost)

    err = _pick(row, "error", "error_message", "exception")
    raw_status = str(_pick(row, "status", default=("error" if err else "ok")))
    status = "error" if (err or raw_status.lower() in ("error", "failed", "failure")) else "ok"

    prompt_txt = _extract_prompt_str(row)
    in_payload = _pick(row, "input_payload", "input_record", "inputs", "input")
    out_payload = _pick(row, "output_payload", "output", "response", "completion", "answer", "result")
    ts = str(_pick(row, "timestamp", "created_at", "time", default=""))
    s_ns, e_ns = resolve_span_interval_ns(row, lat_ms)
    ctx = extract_span_context_fields(row)

    sp = SpanRecord(
        span_id=sid,
        parent_span_id=str(parent_sid) if parent_sid else None,
        node_id=nid,
        name=nid,
        model_id=model_id or None,
        provider=provider or None,
        start_time_ns=s_ns,
        end_time_ns=e_ns,
        latency_ms=round(lat_ms, 3),
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        cached_tokens=cached_tok,
        cost_usd=cost,
        input_payload=in_payload,
        output_payload=out_payload,
        prompt_text=prompt_txt,
        status=status,
        error=str(err) if err else None,
        **ctx,
    )
    return tid, wf, sp, ts, row.get("input_record")


def _load_rows_from_file(path: Path) -> List[Dict[str, Any]]:
    suf = path.suffix.lower()
    if suf == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    if suf in (".jsonl", ".ndjson") or (not text.startswith(("{", "[")) and "\n" in text):
        rows: List[Dict[str, Any]] = []
        for ln in text.splitlines():
            s = ln.strip()
            if s:
                try:
                    item = json.loads(s)
                    if isinstance(item, dict):
                        rows.append(item)
                except Exception:
                    continue
        return rows
    try:
        doc = json.loads(text)
    except Exception:
        return []
    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    if isinstance(doc, dict):
        if isinstance(doc.get("spans"), list):
            base_tid = doc.get("trace_id") or doc.get("run_id") or path.stem
            return [{"trace_id": base_tid, **sp} for sp in doc["spans"] if isinstance(sp, dict)]
        if isinstance(doc.get("traces"), list):
            return [r for r in doc["traces"] if isinstance(r, dict)]
        return [doc]
    return []


def import_generic_traces(
    source: Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]],
    *,
    workflow_id: Optional[str] = None,
) -> List[ExecutionTrace]:
    """Import arbitrary JSON/JSONL/NDJSON/CSV rows into canonical `ExecutionTrace`s."""
    rows: List[Dict[str, Any]] = []
    if isinstance(source, dict):
        rows = [source]
    elif isinstance(source, (list, tuple)) and (not source or isinstance(source[0], dict)):
        rows = [dict(r) for r in source if isinstance(r, dict)]
    else:
        p = Path(source)
        if p.is_file():
            rows = _load_rows_from_file(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in SKIP_DIRS for part in child.parts) or not child.is_file():
                    continue
                if child.suffix.lower() in (".json", ".jsonl", ".ndjson", ".csv"):
                    rows.extend(_load_rows_from_file(child))

    if not rows:
        return []

    default_wf = workflow_id or (Path(source).stem if isinstance(source, (str, Path)) else "dropped_workflow")
    grouped: Dict[str, Dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        tid, wf, sp, ts, in_rec = _parse_generic_row(r, idx, default_wf)
        rec = grouped.setdefault(tid, {"wf": workflow_id or wf, "ts": ts, "spans": [], "in_rec": {}})
        rec["spans"].append(sp)
        if ts and not rec["ts"]:
            rec["ts"] = ts
        if isinstance(in_rec, dict) and not rec["in_rec"]:
            rec["in_rec"] = in_rec

    traces: List[ExecutionTrace] = []
    for tid, rec in grouped.items():
        spans: List[SpanRecord] = rec["spans"]
        any_err = any(sp.status != "ok" for sp in spans)
        traces.append(
            ExecutionTrace(
                trace_id=tid,
                workflow_id=rec["wf"],
                source_format="generic",
                timestamp=rec["ts"],
                status="ERROR" if any_err else "SUCCESS",
                total_latency_ms=round(sum(s.latency_ms for s in spans), 3),
                prompt_tokens=sum(s.prompt_tokens for s in spans),
                completion_tokens=sum(s.completion_tokens for s in spans),
                total_tokens=sum(s.total_tokens for s in spans),
                total_cost_usd=round(sum(s.cost_usd for s in spans), 8),
                spans=spans,
                input_record=dict(rec["in_rec"]),
                session_id=next((s.session_id for s in spans if s.session_id), None),
                turn_index=next((s.turn_index for s in spans if s.turn_index is not None), None),
                branch_label=next((s.branch_label for s in spans if s.branch_label), None),
            )
        )
    return traces


def synthesize_graph_from_traces(
    traces: Iterable[ExecutionTrace],
    workflow_id: Optional[str] = None,
) -> WorkflowGraph:
    """Synthesize a canonical `WorkflowGraph` strictly from runtime trace spans (trace-only drops)."""
    tr_list = list(traces)
    wf = workflow_id or (tr_list[0].workflow_id if tr_list else "trace_workflow")
    node_spans: Dict[str, List[SpanRecord]] = defaultdict(list)
    true_edges: set[Tuple[str, str]] = set()
    observed_edges: set[Tuple[str, str]] = set()

    for tr in tr_list:
        by_sid = {s.span_id: s.node_id for s in tr.spans}
        for i, sp in enumerate(tr.spans):
            node_spans[sp.node_id].append(sp)
            if sp.parent_span_id and sp.parent_span_id in by_sid:
                src = by_sid[sp.parent_span_id]
                if src != sp.node_id:
                    true_edges.add((src, sp.node_id))
            elif i > 0:
                prev = tr.spans[i - 1].node_id
                if prev != sp.node_id:
                    observed_edges.add((prev, sp.node_id))

    nodes: List[AgentNode] = []
    for nid, sps in node_spans.items():
        models = Counter(s.model_id for s in sps if s.model_id)
        model_id = models.most_common(1)[0][0] if models else "openai/gpt-oss-120b"
        provs = Counter(s.provider for s in sps if s.provider)
        prov = provs.most_common(1)[0][0] if provs else infer_provider(set(), model_id)
        prompts = [s.prompt_text for s in sps if s.prompt_text]
        sys_p = max(prompts, key=len) if prompts else ""
        in_keys: set[str] = set()
        out_keys: set[str] = set()
        for s in sps:
            if isinstance(s.input_payload, dict):
                in_keys.update(str(k) for k in s.input_payload.keys())
            if isinstance(s.output_payload, dict):
                out_keys.update(str(k) for k in s.output_payload.keys())
        nodes.append(
            AgentNode(
                node_id=nid,
                label=nid,
                framework="trace_inferred",
                kind="llm_call",
                model=ModelConfig(provider=prov, model_id=model_id),
                prompt=build_prompt_template(system_prompt=sys_p, output_fields=sorted(out_keys)),
                input_fields=sorted(in_keys),
                output_fields=sorted(out_keys),
                dependencies=sorted({src for src, tgt in true_edges if tgt == nid}),
                purity_status="unknown_opaque",
                is_validation_gate=is_validation_name(nid, sys_p[:300]),
            )
        )

    edges = [DataEdge(source_node=src, target_node=tgt, edge_kind="data_flow") for src, tgt in sorted(true_edges)]
    edges.extend(
        DataEdge(source_node=src, target_node=tgt, edge_kind="observed_execution_order")
        for src, tgt in sorted(observed_edges - true_edges)
    )
    incoming = {e.target_node for e in edges}
    entry_nodes = sorted([n.node_id for n in nodes if n.node_id not in incoming])
    return WorkflowGraph(
        workflow_id=wf,
        name=wf,
        frameworks_detected=["trace_inferred"],
        nodes=nodes,
        edges=edges,
        entry_nodes=entry_nodes,
    )
