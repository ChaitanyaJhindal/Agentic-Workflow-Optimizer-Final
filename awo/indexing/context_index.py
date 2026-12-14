"""
Universal Context Indexing, 6-Bucket Attribution & Structural Noise Analyzer.
Segments any span's input messages/prompt into 6 universal buckets, extracts discrete
candidate blocks (schemas, tools, RAG chunks, history turns), and indexes `span_context_stats`
into SQLite for zero-token `TraceAnalyst` recipes and Engine 7 deterministic lenses.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import tiktoken

from awo.ir.context_models import PromptBucketBreakdown
from awo.ir.models import AgentNode, ExecutionTrace, SpanRecord, WorkflowGraph

try:
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)

_CTX_DDL = """
CREATE TABLE IF NOT EXISTS span_context_stats (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    workflow_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    session_id TEXT,
    turn_index INTEGER,
    attempt_index INTEGER,
    branch_label TEXT,
    static_tokens INTEGER,
    schema_tool_tokens INTEGER,
    rag_tokens INTEGER,
    history_tokens INTEGER,
    data_tool_output_tokens INTEGER,
    retry_feedback_tokens INTEGER,
    structural_noise_ratio REAL,
    cache_control_wired INTEGER
);
CREATE INDEX IF NOT EXISTS idx_span_ctx_wf_node ON span_context_stats(workflow_id, node_id);
CREATE INDEX IF NOT EXISTS idx_span_ctx_wf_sess ON span_context_stats(workflow_id, session_id, turn_index);
"""

_RAG_HINT_RE = re.compile(r"(?:<document|<chunk|<context|<evidence|###\s*(?:Document|Context|Chunk|Retrieved|Reference)|\[Document\s*\d+\])", re.IGNORECASE)
_SCHEMA_HINT_RE = re.compile(r"(?:CREATE\s+TABLE|\$schema|\"properties\"|\"type\"\s*:\s*\"object\"|Available\s+Tools?:|Tool\s+Definitions?:)", re.IGNORECASE)
_RETRY_HINT_RE = re.compile(r"(?:retry|validation\s+error|previous\s+attempt|schema\s+error|fix\s+the\s+following|failed\s+with|traceback)", re.IGNORECASE)
_HTML_XML_RE = re.compile(r"<[a-zA-Z][^>]{1,80}>[\s\S]*?</[a-zA-Z][^>]{1,40}>")
_MD_TABLE_RE = re.compile(r"(?:^\|[^\n]+\|\s*$\n?){2,}", re.MULTILINE)
_JSON_BLOB_RE = re.compile(r"\{[\s\S]{80,}?\}|\[[\s\S]{80,}?\]")
_STACKTRACE_RE = re.compile(r"Traceback \(most recent call last\):[\s\S]{40,}|at\s+\S+\s*\([^\n]+:\d+:\d+\)")


def _to_opt_int(val: Any) -> Optional[int]:
    try:
        return int(val) if val not in (None, "") else None
    except (TypeError, ValueError):
        return None


def extract_span_context_fields(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Extract optional structured context fields from raw trace dicts without breaking legacy schemas."""
    if not isinstance(raw, dict):
        return {}
    msgs = raw.get("messages") if isinstance(raw.get("messages"), list) else []
    tools = raw.get("tool_schemas") if isinstance(raw.get("tool_schemas"), list) else (
        raw.get("tools") if isinstance(raw.get("tools"), list) else []
    )
    tcalls = raw.get("tool_calls") if isinstance(raw.get("tool_calls"), list) else []
    sess = raw.get("session_id") or raw.get("conversation_id") or raw.get("thread_id")
    turn_idx = _to_opt_int(raw.get("turn_index") if "turn_index" in raw else (raw.get("step_index") if "step_index" in raw else raw.get("turn")))
    att_idx = _to_opt_int(raw.get("attempt_index") if "attempt_index" in raw else (raw.get("retry_attempt") if "retry_attempt" in raw else raw.get("attempt"))) or 0
    branch = raw.get("branch_label") or raw.get("route_label") or raw.get("intent") or raw.get("branch") or raw.get("route")
    cw = raw.get("cache_control_wired")
    if cw is None and msgs:
        cw = any(
            isinstance(m, dict) and (
                isinstance(m.get("cache_control"), dict)
                or (isinstance(m.get("content"), list) and any(isinstance(p, dict) and "cache_control" in p for p in m["content"]))
            )
            for m in msgs
        )
    return {
        "messages": [dict(m) for m in msgs if isinstance(m, dict)],
        "tool_schemas": [dict(t) if isinstance(t, dict) else {"name": str(t)} for t in tools],
        "tool_calls": [dict(tc) if isinstance(tc, dict) else {"raw": str(tc)} for tc in tcalls],
        "session_id": str(sess) if sess not in (None, "") else None,
        "turn_index": turn_idx,
        "attempt_index": max(0, att_idx),
        "branch_label": str(branch) if branch not in (None, "") else None,
        "cache_control_wired": bool(cw) if cw is not None else None,
    }


def msg_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or json.dumps(p, default=str)) if isinstance(p, dict) else str(p) for p in content)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, default=str)


def render_span_wire_prompt(span: SpanRecord, *, sort_json: bool = False) -> str:
    """Reconstruct exact prompt wire stream for byte-level LCP comparison."""
    parts: List[str] = []
    if span.tool_schemas:
        parts.append("TOOLS:" + json.dumps(span.tool_schemas, sort_keys=sort_json, ensure_ascii=False, default=str))
    if span.messages:
        for m in span.messages:
            role = str(m.get("role") or "user")
            txt = msg_content_text(m.get("content"))
            if sort_json and txt.lstrip().startswith(("{", "[")):
                try:
                    txt = json.dumps(json.loads(txt), sort_keys=True, ensure_ascii=False)
                except Exception:
                    pass
            parts.append(f"[{role}]\n{txt}")
    elif span.prompt_text:
        parts.append(span.prompt_text)
    elif span.input_payload is not None:
        parts.append(json.dumps(span.input_payload, sort_keys=sort_json, ensure_ascii=False, default=str) if not isinstance(span.input_payload, str) else span.input_payload)
    return "\n".join(parts)


def compute_structural_noise_ratio(texts: Sequence[str]) -> float:
    """Compute share of history/tool tokens consumed by raw JSON blobs, MD pipe tables, HTML, or stack traces."""
    joined = "\n".join(t for t in texts if t)
    tot_tok = max(1, count_tokens(joined))
    if not joined.strip():
        return 0.0
    noise_spans: List[str] = []
    for pat in (_JSON_BLOB_RE, _MD_TABLE_RE, _HTML_XML_RE, _STACKTRACE_RE):
        noise_spans.extend(pat.findall(joined))
    noise_tok = sum(count_tokens(s) for s in noise_spans)
    return round(min(1.0, noise_tok / tot_tok), 4)


def segment_span_into_buckets(
    span: SpanRecord,
    node: Optional[AgentNode] = None,
) -> Tuple[PromptBucketBreakdown, List[Dict[str, Any]], float]:
    """Classify a span into 6 universal token buckets, candidate blocks, and structural noise ratio."""
    b = {"static": 0, "schema_tool": 0, "rag": 0, "history": 0, "data": 0, "retry": 0}
    blocks: List[Dict[str, Any]] = []
    noise_texts: List[str] = []

    for i, ts in enumerate(span.tool_schemas):
        raw = json.dumps(ts, sort_keys=True, ensure_ascii=False, default=str)
        tok = count_tokens(raw)
        b["schema_tool"] += tok
        fn = (ts.get("function") if isinstance(ts.get("function"), dict) else ts) or {}
        lbl = str(fn.get("name") or f"tool_{i}")
        blocks.append({"block_id": f"{span.node_id}:tool:{lbl}", "bucket": "injected_schemas_or_tools", "label": f"tool:{lbl}", "text": raw, "tokens": tok})

    msgs = span.messages or ([{"role": "system", "content": span.prompt_text}] if span.prompt_text else [])
    last_user_idx = max((i for i, m in enumerate(msgs) if str(m.get("role") or "").lower() == "user"), default=-1)

    for i, m in enumerate(msgs):
        role = str(m.get("role") or "user").lower()
        txt = msg_content_text(m.get("content"))
        if not txt.strip():
            continue
        tok = count_tokens(txt)
        if role in ("system", "developer"):
            if _SCHEMA_HINT_RE.search(txt):
                b["schema_tool"] += tok
                blocks.append({"block_id": f"{span.node_id}:schema:{i}", "bucket": "injected_schemas_or_tools", "label": f"schema_msg_{i}", "text": txt, "tokens": tok})
            else:
                b["static"] += tok
        elif role == "tool":
            b["data"] += tok
            noise_texts.append(txt)
            blocks.append({"block_id": f"{span.node_id}:toolout:{i}", "bucket": "runtime_data_or_tool_outputs", "label": f"tool_output_{i}", "text": txt, "tokens": tok})
        elif role == "assistant" or (role == "user" and i < last_user_idx):
            b["history"] += tok
            noise_texts.append(txt)
            if tok >= 100:
                blocks.append({"block_id": f"{span.node_id}:hist:{i}", "bucket": "conversation_history", "label": f"history_turn_{i}", "text": txt, "tokens": tok})
        else:
            if (span.attempt_index > 0 or _RETRY_HINT_RE.search(txt)) and tok >= 20:
                b["retry"] += tok
            elif _RAG_HINT_RE.search(txt):
                b["rag"] += tok
                blocks.append({"block_id": f"{span.node_id}:rag:{i}", "bucket": "retrieved_rag_or_evidence", "label": f"rag_block_{i}", "text": txt, "tokens": tok})
            elif _SCHEMA_HINT_RE.search(txt):
                b["schema_tool"] += tok
                blocks.append({"block_id": f"{span.node_id}:schema:{i}", "bucket": "injected_schemas_or_tools", "label": f"schema_block_{i}", "text": txt, "tokens": tok})
            else:
                b["data"] += tok
                noise_texts.append(txt)
                if tok >= 100:
                    blocks.append({"block_id": f"{span.node_id}:data:{i}", "bucket": "runtime_data_or_tool_outputs", "label": f"runtime_block_{i}", "text": txt, "tokens": tok})

        # Split large embedded RAG/schema chunks separated by double newlines or XML tags
        for j, chunk in enumerate(re.split(r"\n(?=<document|<chunk|###\s*(?:Document|Schema|Table|Evidence))", txt)):
            ctok = count_tokens(chunk)
            if ctok >= 140 and ctok < tok * 0.9:
                cbucket = "retrieved_rag_or_evidence" if _RAG_HINT_RE.search(chunk) else ("injected_schemas_or_tools" if _SCHEMA_HINT_RE.search(chunk) else "runtime_data_or_tool_outputs")
                blocks.append({"block_id": f"{span.node_id}:sec:{i}_{j}", "bucket": cbucket, "label": chunk.splitlines()[0][:48].strip(), "text": chunk, "tokens": ctok})

    if not msgs and span.input_payload is not None:
        raw_in = json.dumps(span.input_payload, default=str) if not isinstance(span.input_payload, str) else span.input_payload
        tok = count_tokens(raw_in)
        b["data"] += tok
        noise_texts.append(raw_in)

    tot = sum(b.values()) or int(span.prompt_tokens) or (node.prompt.estimated_prompt_tokens if node else 0)
    if not msgs and tot > 0 and span.prompt_tokens >= tot:
        static_est = min(tot, count_tokens(node.prompt.system_prompt) if (node and node.prompt.system_prompt) else (node.prompt.estimated_prompt_tokens if node else 0))
        if static_est == 0 and tot > 0:
            static_est = min(tot, int(tot * 0.15))
        b["static"] = max(b["static"], static_est)
        b["data"] = max(b["data"], max(0, tot - b["static"]))
        tot = sum(b.values())
    elif b["static"] == 0 and tot > 0 and span.prompt_tokens > tot:
        b["static"] = max(0, span.prompt_tokens - tot)
        tot = sum(b.values())

    breakdown = PromptBucketBreakdown(
        node_id=span.node_id,
        model_id=span.model_id or (node.model.model_id if node else ""),
        call_count=1,
        static_instructions=b["static"],
        injected_schemas_or_tools=b["schema_tool"],
        retrieved_rag_or_evidence=b["rag"],
        conversation_history=b["history"],
        runtime_data_or_tool_outputs=b["data"],
        retry_feedback=b["retry"],
        total_tokens=tot,
    )
    return breakdown, blocks, compute_structural_noise_ratio(noise_texts)


def init_context_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(_CTX_DDL)


def index_span_context_stats(
    conn: sqlite3.Connection,
    wf_id: str,
    graph: WorkflowGraph,
    traces: Sequence[ExecutionTrace],
) -> None:
    nmap = graph.node_map()
    conn.execute("DELETE FROM span_context_stats WHERE workflow_id=?", (wf_id,))
    for tr in traces:
        for sp in tr.spans:
            node = nmap.get(sp.node_id)
            bk, _, noise = segment_span_into_buckets(sp, node)
            cw = sp.cache_control_wired if sp.cache_control_wired is not None else bool((node.metadata.get("context_forensics") or {}).get("cache_control_wired") if node else False)
            conn.execute(
                "INSERT OR REPLACE INTO span_context_stats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    sp.span_id,
                    tr.trace_id,
                    wf_id,
                    sp.node_id,
                    sp.session_id or tr.session_id,
                    sp.turn_index if sp.turn_index is not None else tr.turn_index,
                    sp.attempt_index,
                    sp.branch_label or tr.branch_label,
                    bk.static_instructions,
                    bk.injected_schemas_or_tools,
                    bk.retrieved_rag_or_evidence,
                    bk.conversation_history,
                    bk.runtime_data_or_tool_outputs,
                    bk.retry_feedback,
                    noise,
                    int(cw),
                ),
            )


def get_context_dataframe(conn: sqlite3.Connection, workflow_id: str) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM span_context_stats WHERE workflow_id=?", conn, params=(workflow_id,))
