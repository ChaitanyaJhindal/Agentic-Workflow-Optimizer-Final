"""
SQLite Relational Trace, Graph & Field Statistics Index.
Indexes raw workflow graphs and traces into normalized queryable tables so the Python
Trace Analyst executes exact SQL/Pandas aggregations instead of dumping raw traces to LLMs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import pandas as pd

from awo.indexing.budget_packer import minified_json, pack_field_profiles
from awo.indexing.context_index import get_context_dataframe, index_span_context_stats, init_context_tables
from awo.ir.models import ExecutionTrace, WorkflowGraph

_DDL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    source_format TEXT,
    status TEXT,
    timestamp TEXT,
    total_latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    total_cost_usd REAL,
    input_hash TEXT
);
CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    workflow_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    name TEXT,
    model_id TEXT,
    provider TEXT,
    latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    cached_tokens INTEGER,
    cost_usd REAL,
    prompt_hash TEXT,
    status TEXT,
    error_text TEXT,
    output_keys_json TEXT,
    output_bytes INTEGER
);
CREATE TABLE IF NOT EXISTS nodes (
    workflow_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    framework TEXT,
    kind TEXT,
    model_id TEXT,
    provider TEXT,
    source_file TEXT,
    start_line INTEGER,
    end_line INTEGER,
    prompt_tokens INTEGER,
    prompt_hash TEXT,
    is_validation_gate INTEGER,
    pure_computation INTEGER,
    tools_json TEXT,
    input_fields_json TEXT,
    output_fields_json TEXT,
    system_prompt TEXT,
    PRIMARY KEY (workflow_id, node_id)
);
CREATE TABLE IF NOT EXISTS edges (
    workflow_id TEXT NOT NULL,
    source_node TEXT NOT NULL,
    target_node TEXT NOT NULL,
    edge_kind TEXT,
    fields_json TEXT
);
CREATE TABLE IF NOT EXISTS field_stats (
    workflow_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    field_name TEXT NOT NULL,
    dtype TEXT,
    avg_bytes REAL,
    max_bytes INTEGER,
    est_tokens REAL,
    null_rate REAL,
    nunique_count INTEGER,
    sample_preview TEXT,
    PRIMARY KEY (workflow_id, node_id, field_name)
);
CREATE INDEX IF NOT EXISTS idx_traces_wf_status ON traces(workflow_id, status);
CREATE INDEX IF NOT EXISTS idx_spans_wf_node ON spans(workflow_id, node_id);
CREATE INDEX IF NOT EXISTS idx_spans_wf_cost ON spans(workflow_id, cost_usd);
CREATE INDEX IF NOT EXISTS idx_spans_wf_lat ON spans(workflow_id, latency_ms);
CREATE INDEX IF NOT EXISTS idx_spans_wf_phash ON spans(workflow_id, prompt_hash);
"""


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16] if text else ""


def _output_keys_and_bytes(payload: Any) -> Tuple[List[str], int]:
    if payload is None:
        return [], 0
    if isinstance(payload, dict):
        keys = [str(k) for k in list(payload.keys())[:30]]
        raw = minified_json(payload)
        return keys, len(raw.encode("utf-8", errors="replace"))
    raw = str(payload)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return [str(k) for k in list(parsed.keys())[:30]], len(raw.encode("utf-8", errors="replace"))
    except Exception:
        pass
    return [], len(raw.encode("utf-8", errors="replace"))


class TraceIndex:
    """Thread-safe SQLite index storing normalized trace/node telemetry and field statistics."""

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._db_target = str(db_path)
        if self._db_target != ":memory:":
            Path(self._db_target).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_target, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.executescript(_DDL)
        init_context_tables(self._conn)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def index_workflow(
        self,
        graph: WorkflowGraph,
        traces: Sequence[ExecutionTrace] = (),
    ) -> Dict[str, int]:
        """Idempotently index `graph` nodes/edges, `traces`/spans, and per-field payload stats."""
        wf_id = graph.workflow_id
        field_buckets: Dict[Tuple[str, str], List[Any]] = {}

        with self._lock:
            self._conn.execute("DELETE FROM edges WHERE workflow_id=?", (wf_id,))
            self._conn.execute("DELETE FROM field_stats WHERE workflow_id=?", (wf_id,))
            self._conn.execute("DELETE FROM nodes WHERE workflow_id=?", (wf_id,))

            for n in graph.nodes:
                sys_p = n.prompt.system_prompt or ""
                p_tok = n.prompt.estimated_prompt_tokens or max(0, len(sys_p) // 4)
                self._conn.execute(
                    "INSERT OR REPLACE INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        wf_id,
                        n.node_id,
                        n.framework,
                        n.kind,
                        n.model.model_id,
                        n.model.provider,
                        n.source_file,
                        n.start_line,
                        n.end_line,
                        p_tok,
                        _hash_text(sys_p),
                        int(n.is_validation_gate),
                        int(n.pure_computation),
                        minified_json([t.name for t in n.tools]),
                        minified_json(n.input_fields),
                        minified_json(n.output_fields),
                        sys_p,
                    ),
                )

            for e in graph.edges:
                self._conn.execute(
                    "INSERT INTO edges VALUES (?,?,?,?,?)",
                    (wf_id, e.source_node, e.target_node, e.edge_kind, minified_json(e.fields_consumed)),
                )

            span_count = 0
            for tr in traces:
                in_hash = _hash_text(minified_json(tr.input_record)) if tr.input_record else _hash_text(tr.trace_id)
                self._conn.execute(
                    "INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        tr.trace_id,
                        wf_id,
                        tr.source_format,
                        tr.status,
                        tr.timestamp,
                        float(tr.total_latency_ms),
                        int(tr.prompt_tokens),
                        int(tr.completion_tokens),
                        int(tr.total_tokens),
                        float(tr.total_cost_usd),
                        in_hash,
                    ),
                )
                for sp in tr.spans:
                    span_count += 1
                    okeys, obytes = _output_keys_and_bytes(sp.output_payload)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO spans VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            sp.span_id,
                            tr.trace_id,
                            wf_id,
                            sp.node_id,
                            sp.name,
                            sp.model_id or "",
                            sp.provider or "",
                            float(sp.latency_ms),
                            int(sp.prompt_tokens),
                            int(sp.completion_tokens),
                            int(sp.total_tokens),
                            int(sp.cached_tokens),
                            float(sp.cost_usd),
                            _hash_text(sp.prompt_text),
                            sp.status,
                            (sp.error or "")[:240],
                            minified_json(okeys),
                            obytes,
                        ),
                    )
                    if isinstance(sp.output_payload, dict):
                        for k, v in sp.output_payload.items():
                            field_buckets.setdefault((sp.node_id, str(k)), []).append(v)
                    elif isinstance(sp.input_payload, dict):
                        for k, v in sp.input_payload.items():
                            field_buckets.setdefault((sp.node_id, str(k)), []).append(v)

            by_node: Dict[str, Dict[str, List[Any]]] = {}
            for (nid, fname), vals in field_buckets.items():
                by_node.setdefault(nid, {})[fname] = vals
            for nid, fmap in by_node.items():
                profs = pack_field_profiles(fmap)
                for fname, st in profs.items():
                    self._conn.execute(
                        "INSERT OR REPLACE INTO field_stats VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (
                            wf_id,
                            nid,
                            fname,
                            st["dtype"],
                            st["avg_bytes"],
                            st["max_bytes"],
                            st["avg_tokens"],
                            round(st["null_pct"] / 100.0, 3),
                            st["nunique"],
                            str(st["sample_preview"])[:100],
                        ),
                    )
            self._conn.commit()
            index_span_context_stats(self._conn, wf_id, graph, traces)
            self._conn.commit()

        return {
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "traces": len(traces),
            "spans": span_count,
            "field_stats": sum(len(v) for v in by_node.values()) if traces else 0,
        }

    def get_dataframes(self, workflow_id: str) -> Dict[str, pd.DataFrame]:
        """Return clean DataFrames (`df_traces`, `df_spans`, `df_nodes`, `df_edges`, `df_field_stats`)."""
        with self._lock:
            df_traces = pd.read_sql_query("SELECT * FROM traces WHERE workflow_id=?", self._conn, params=(workflow_id,))
            df_spans = pd.read_sql_query("SELECT * FROM spans WHERE workflow_id=?", self._conn, params=(workflow_id,))
            df_nodes = pd.read_sql_query(
                "SELECT workflow_id,node_id,framework,kind,model_id,provider,source_file,"
                "start_line,end_line,prompt_tokens,prompt_hash,is_validation_gate,pure_computation,"
                "tools_json,input_fields_json,output_fields_json FROM nodes WHERE workflow_id=?",
                self._conn,
                params=(workflow_id,),
            )
            df_edges = pd.read_sql_query("SELECT * FROM edges WHERE workflow_id=?", self._conn, params=(workflow_id,))
            df_field_stats = pd.read_sql_query(
                "SELECT * FROM field_stats WHERE workflow_id=?", self._conn, params=(workflow_id,)
            )
            df_span_context = get_context_dataframe(self._conn, workflow_id)
        return {
            "df_traces": df_traces,
            "df_spans": df_spans,
            "df_nodes": df_nodes,
            "df_edges": df_edges,
            "df_field_stats": df_field_stats,
            "df_span_context": df_span_context,
        }

    def schema_and_profile(self, workflow_id: str) -> str:
        """Emit compact schema + live aggregate profile (`<= 450` tokens) for TraceAnalyst."""
        dfs = self.get_dataframes(workflow_id)
        lines: List[str] = [f"Workflow='{workflow_id}' Indexed Tables:"]
        for name, df in dfs.items():
            cols = ", ".join(f"{c}({str(df[c].dtype)[:7]})" for c in df.columns if c != "workflow_id")
            lines.append(f"- {name} [{len(df)} rows]: {cols}")
            if not df.empty:
                for num_col in ("total_cost_usd", "cost_usd", "total_latency_ms", "latency_ms", "total_tokens", "est_tokens"):
                    if num_col in df.columns:
                        s = pd.to_numeric(df[num_col], errors="coerce").dropna()
                        if not s.empty:
                            lines.append(
                                f"  stat {num_col}: min={s.min():.4g} avg={s.mean():.4g} max={s.max():.4g}"
                            )
        return "\n".join(lines)

    def stratified_sample_trace_ids(self, workflow_id: str, k: int = 12) -> List[str]:
        """Select error + deduplicated latency/cost percentile medoids in pure SQL/Python."""
        dfs = self.get_dataframes(workflow_id)
        df = dfs["df_traces"]
        if df.empty:
            return []
        picked: List[str] = []
        seen_hashes: set[str] = set()

        errs = df[~df["status"].astype(str).str.upper().isin(["SUCCESS", "OK"])]
        for _, r in errs.iterrows():
            tid = str(r["trace_id"])
            if tid not in picked:
                picked.append(tid)
                seen_hashes.add(str(r.get("input_hash") or tid))
            if len(picked) >= k:
                return picked[:k]

        dedup = df.drop_duplicates(subset=["input_hash"]).copy() if "input_hash" in df.columns else df.copy()
        dedup = dedup.sort_values(["total_cost_usd", "total_latency_ms"], ascending=[True, True]).reset_index(drop=True)
        n = len(dedup)
        if n == 0:
            return picked[:k]
        step_count = max(1, k - len(picked))
        indices = sorted({min(n - 1, int(round(i * (n - 1) / max(1, step_count - 1)))) for i in range(step_count)})
        for idx in indices:
            tid = str(dedup.iloc[idx]["trace_id"])
            if tid not in picked:
                picked.append(tid)
        return picked[:k]
