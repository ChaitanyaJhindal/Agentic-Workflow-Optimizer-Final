"""
Framework-Agnostic Runtime Trace Collector.
Ingests OpenTelemetry GenAI OTLP JSON spans, AWO Proxy SQLite/JSONL logs,
and legacy `Target-MAS-Dataset-main` runtime traces into canonical `ExecutionTrace`s.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from awo.indexing.context_index import extract_span_context_fields
from awo.ingestion.generic_traces import import_generic_traces
from awo.ingestion.timestamp_utils import resolve_span_interval_ns
from awo.ir.models import ExecutionTrace, SpanRecord
from awo.providers.base import estimate_cost_usd


def _otel_attr_map(raw_attrs: Any) -> Dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return dict(raw_attrs)
    out: Dict[str, Any] = {}
    if not isinstance(raw_attrs, list):
        return out
    for item in raw_attrs:
        if not isinstance(item, dict) or "key" not in item:
            continue
        k = str(item["key"])
        val_obj = item.get("value")
        if not isinstance(val_obj, dict):
            out[k] = val_obj
            continue
        for vk in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if vk in val_obj:
                v = val_obj[vk]
                if vk == "intValue":
                    try:
                        v = int(v)
                    except Exception:
                        pass
                out[k] = v
                break
    return out


def import_otel_traces(
    source: Union[str, Path, Dict[str, Any], List[Dict[str, Any]]],
    *,
    workflow_id: str = "otel_workflow",
) -> List[ExecutionTrace]:
    """Parse OTLP JSON (`resourceSpans -> scopeSpans -> spans`) reading `gen_ai.*` attributes."""
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source

    payloads = raw if isinstance(raw, list) else [raw]
    traces_by_id: Dict[str, Dict[str, Any]] = {}

    for doc in payloads:
        if not isinstance(doc, dict):
            continue
        for r_span in doc.get("resourceSpans") or []:
            res_attrs = _otel_attr_map((r_span.get("resource") or {}).get("attributes"))
            svc_wf = str(res_attrs.get("service.name") or workflow_id)
            for sc_span in r_span.get("scopeSpans") or []:
                for sp in sc_span.get("spans") or []:
                    attrs = _otel_attr_map(sp.get("attributes"))
                    tid = str(sp.get("traceId") or "otel_trace_1")
                    sid = str(sp.get("spanId") or f"span_{len(traces_by_id)}")
                    s_ns = int(sp.get("startTimeUnixNano") or 0)
                    e_ns = int(sp.get("endTimeUnixNano") or s_ns)
                    lat_ms = max(0.0, (e_ns - s_ns) / 1_000_000.0) if e_ns >= s_ns else 0.0

                    model_id = str(attrs.get("gen_ai.request.model") or attrs.get("gen_ai.response.model") or "")
                    provider = str(attrs.get("gen_ai.system") or "")
                    p_tok = int(attrs.get("gen_ai.usage.input_tokens") or attrs.get("gen_ai.usage.prompt_tokens") or 0)
                    c_tok = int(attrs.get("gen_ai.usage.output_tokens") or attrs.get("gen_ai.usage.completion_tokens") or 0)
                    cached_tok = int(attrs.get("gen_ai.usage.cache_read_input_tokens") or 0)
                    node_id = str(
                        attrs.get("awo.node_id")
                        or attrs.get("gen_ai.agent.name")
                        or sp.get("name")
                        or sid
                    )
                    cost = estimate_cost_usd(model_id, p_tok, c_tok, cached_tokens=cached_tok) if (p_tok or c_tok) else 0.0
                    status_code = str(((sp.get("status") or {}).get("code")) or "OK")
                    prompt_txt = str(attrs.get("gen_ai.prompt") or attrs.get("gen_ai.system_prompt") or "")
                    output_raw = attrs.get("gen_ai.completion") or attrs.get("gen_ai.output")

                    rec = traces_by_id.setdefault(
                        tid,
                        {"workflow_id": svc_wf, "spans": [], "min_ns": s_ns, "max_ns": e_ns, "ok": True},
                    )
                    if s_ns > 0 and (rec["min_ns"] == 0 or s_ns < rec["min_ns"]):
                        rec["min_ns"] = s_ns
                    if e_ns > rec["max_ns"]:
                        rec["max_ns"] = e_ns
                    if status_code in ("ERROR", "STATUS_CODE_ERROR", "2"):
                        rec["ok"] = False

                    rec["spans"].append(
                        SpanRecord(
                            span_id=sid,
                            parent_span_id=sp.get("parentSpanId"),
                            node_id=node_id,
                            name=str(sp.get("name") or node_id),
                            model_id=model_id or None,
                            provider=provider or None,
                            start_time_ns=s_ns,
                            end_time_ns=e_ns,
                            latency_ms=round(lat_ms, 3),
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_tokens=p_tok + c_tok,
                            cached_tokens=cached_tok,
                            cost_usd=cost,
                            output_payload=output_raw,
                            prompt_text=prompt_txt,
                            status="ok" if status_code not in ("ERROR", "STATUS_CODE_ERROR", "2") else "error",
                            **extract_span_context_fields(attrs),
                        )
                    )

    results: List[ExecutionTrace] = []
    for tid, rec in traces_by_id.items():
        spans: List[SpanRecord] = rec["spans"]
        tot_lat = (
            max(0.0, (rec["max_ns"] - rec["min_ns"]) / 1_000_000.0)
            if rec["max_ns"] > rec["min_ns"]
            else sum(s.latency_ms for s in spans)
        )
        results.append(
            ExecutionTrace(
                trace_id=tid,
                workflow_id=rec["workflow_id"],
                source_format="otel_gen_ai",
                status="SUCCESS" if rec["ok"] else "ERROR",
                total_latency_ms=round(tot_lat, 3),
                prompt_tokens=sum(s.prompt_tokens for s in spans),
                completion_tokens=sum(s.completion_tokens for s in spans),
                total_tokens=sum(s.total_tokens for s in spans),
                total_cost_usd=round(sum(s.cost_usd for s in spans), 8),
                spans=spans,
            )
        )
    return results


def import_proxy_traces(
    source: Union[str, Path, List[Dict[str, Any]]],
    *,
    workflow_id: str = "proxy_workflow",
) -> List[ExecutionTrace]:
    """Import AWO OpenAI-compatible proxy logs from JSONL, list of dicts, or SQLite savings table."""
    rows: List[Dict[str, Any]] = []
    if isinstance(source, list):
        rows = [r for r in source if isinstance(r, dict)]
    else:
        p = Path(source)
        if p.suffix in (".sqlite", ".sqlite3", ".db"):
            conn = sqlite3.connect(str(p))
            try:
                cur = conn.execute(
                    "SELECT entry_id, tenant_id, workflow_id, model_routed, tokens_saved, optimized_cost_usd, created_at FROM savings_ledger ORDER BY id ASC"
                )
                for r in cur.fetchall():
                    rows.append({
                        "trace_id": r[0],
                        "tenant_id": r[1],
                        "workflow_id": r[2],
                        "model": r[3],
                        "total_tokens": r[4],
                        "cost_usd": r[5],
                        "timestamp": str(r[6]),
                    })
            finally:
                conn.close()
        else:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text.startswith("["):
                rows = json.loads(text)
            else:
                for line in text.splitlines():
                    if line.strip():
                        rows.append(json.loads(line))

    traces: List[ExecutionTrace] = []
    for idx, r in enumerate(rows):
        tid = str(r.get("trace_id") or r.get("request_id") or f"proxy_{idx}")
        wf = str(r.get("workflow_id") or workflow_id)
        node_id = str(r.get("node_id") or r.get("agent_id") or "proxy_call")
        p_tok = int(r.get("prompt_tokens") or 0)
        c_tok = int(r.get("completion_tokens") or 0)
        t_tok = int(r.get("total_tokens") or (p_tok + c_tok))
        lat_ms = float(r.get("latency_ms") or 0.0)
        cost = float(r.get("cost_usd") or r.get("optimized_cost_usd") or 0.0)
        s_ns, e_ns = resolve_span_interval_ns(r, lat_ms)
        sp = SpanRecord(
            span_id=f"{tid}_s0", node_id=node_id, name=node_id, model_id=r.get("model"),
            start_time_ns=s_ns, end_time_ns=e_ns, latency_ms=lat_ms,
            prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok, cost_usd=cost,
            prompt_text=str(r.get("prompt_text") or ""), output_payload=r.get("output"),
            **extract_span_context_fields(r),
        )
        traces.append(
            ExecutionTrace(
                trace_id=tid,
                workflow_id=wf,
                source_format="awo_proxy",
                timestamp=str(r.get("timestamp") or ""),
                status="SUCCESS",
                total_latency_ms=lat_ms,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                total_cost_usd=cost,
                spans=[sp],
            )
        )
    return traces


def _parse_legacy_trace_dict(
    raw: Dict[str, Any],
    *,
    workflow_id: Optional[str] = None,
    fallback_stem: str = "legacy_trace",
) -> ExecutionTrace:
    wf = str(raw.get("workflow_name") or workflow_id or fallback_stem)
    tid = str(raw.get("run_id") or fallback_stem)
    spans: List[SpanRecord] = []
    for idx, ex in enumerate(raw.get("agent_executions") or []):
        if not isinstance(ex, dict):
            continue
        aid = str(ex.get("agent_id") or f"agent_{idx}")
        p_tok, c_tok = int(ex.get("prompt_tokens") or 0), int(ex.get("completion_tokens") or 0)
        t_tok = int(ex.get("tokens") or (p_tok + c_tok))
        dur_s = float(ex.get("duration_seconds") or 0.0)
        m_id = str(ex.get("model") or raw.get("model") or "openai/gpt-oss-120b")
        cost = float(ex.get("estimated_cost_usd") or 0.0) or (estimate_cost_usd(m_id, p_tok, c_tok) if (p_tok or c_tok) else 0.0)
        s_ns, e_ns = resolve_span_interval_ns(ex, round(dur_s * 1000.0, 2))
        spans.append(SpanRecord(
            span_id=f"{tid}_{aid}_{idx}", node_id=aid, name=str(ex.get("agent_name") or aid),
            model_id=m_id, provider="groq", start_time_ns=s_ns, end_time_ns=e_ns, latency_ms=round(dur_s * 1000.0, 2),
            prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok, cost_usd=cost,
            output_payload=ex.get("output"), status="ok",
        ))
    tot_lat_ms = float(raw.get("duration_seconds") or 0.0) * 1000.0 or sum(s.latency_ms for s in spans)
    return ExecutionTrace(
        trace_id=tid, workflow_id=wf, source_format="legacy_target_mas",
        timestamp=str(raw.get("timestamp") or ""), status=str(raw.get("status") or "SUCCESS"),
        total_latency_ms=round(tot_lat_ms, 2),
        prompt_tokens=int(raw.get("prompt_tokens") or sum(s.prompt_tokens for s in spans)),
        completion_tokens=int(raw.get("completion_tokens") or sum(s.completion_tokens for s in spans)),
        total_tokens=int(raw.get("total_tokens") or sum(s.total_tokens for s in spans)),
        total_cost_usd=float(raw.get("estimated_cost_usd") or sum(s.cost_usd for s in spans)),
        spans=spans, input_record=dict(raw.get("input_snapshot") or {}), final_output=raw.get("final_output"),
    )


def import_legacy_traces(
    source: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    workflow_id: Optional[str] = None,
) -> List[ExecutionTrace]:
    """Import Target-MAS-Dataset-main `live_*.json` runtime traces into `ExecutionTrace`s."""
    files: List[Path] = []
    if isinstance(source, (str, Path)):
        p = Path(source)
        files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    else:
        files = [Path(s) for s in source]

    traces: List[ExecutionTrace] = []
    for f in files:
        if not f.is_file():
            continue
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        if "agent_executions" not in raw and "run_id" not in raw:
            continue
        traces.append(_parse_legacy_trace_dict(raw, workflow_id=workflow_id or f.parent.name, fallback_stem=f.stem))
    return traces


def ingest_traces(
    source: Union[str, Path, Dict[str, Any], List[Dict[str, Any]]],
    *,
    workflow_id: Optional[str] = None,
) -> List[ExecutionTrace]:
    """Auto-detect trace format (OTel, AWO Proxy, Legacy Target-MAS, or arbitrary JSON/JSONL/CSV)."""
    if isinstance(source, dict):
        if "resourceSpans" in source:
            return import_otel_traces(source, workflow_id=workflow_id or "otel_workflow")
        if "agent_executions" in source:
            return [_parse_legacy_trace_dict(source, workflow_id=workflow_id)]
        if "model" in source or "prompt_tokens" in source or "cost_usd" in source:
            return import_proxy_traces([source], workflow_id=workflow_id or "proxy_workflow")
        return import_generic_traces(source, workflow_id=workflow_id)

    if isinstance(source, list):
        if source and isinstance(source[0], dict) and "resourceSpans" in source[0]:
            return import_otel_traces(source, workflow_id=workflow_id or "otel_workflow")
        if source and isinstance(source[0], dict) and all(k in source[0] for k in ("trace_id", "prompt_tokens")):
            return import_proxy_traces(source, workflow_id=workflow_id or "proxy_workflow")
        return import_generic_traces(source, workflow_id=workflow_id)

    p = Path(source)
    if p.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
        return import_proxy_traces(p, workflow_id=workflow_id or "proxy_workflow")
    if p.suffix.lower() in (".csv", ".jsonl", ".ndjson"):
        return import_generic_traces(p, workflow_id=workflow_id)
    if p.is_dir():
        legacy = import_legacy_traces(p, workflow_id=workflow_id)
        if legacy:
            return legacy
        return import_generic_traces(p, workflow_id=workflow_id)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "resourceSpans" in data:
            return import_otel_traces(data, workflow_id=workflow_id or "otel_workflow")
        if isinstance(data, dict) and ("agent_executions" in data or "run_id" in data):
            return import_legacy_traces([p], workflow_id=workflow_id)
        return import_generic_traces(p, workflow_id=workflow_id)
    return []
