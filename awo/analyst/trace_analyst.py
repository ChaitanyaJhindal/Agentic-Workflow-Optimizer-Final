"""
Sandboxed Python Trace Data Analyst:
Executes zero-token deterministic telemetry recipes AND LLM-generated Pandas queries over
SQLite-indexed DataFrames (`df_traces`, `df_spans`, `df_nodes`, `df_edges`, `df_field_stats`),
never dumping raw traces into LLM prompts.
"""

from __future__ import annotations

import ast
import collections
import json
import math
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from awo.analyst.context_recipes import CONTEXT_RECIPES, run_context_recipe
from awo.indexing.budget_packer import pack_trace_summary
from awo.indexing.trace_index import TraceIndex
from awo.providers.base import BaseLLMProvider, LLMRequest

_ALLOWED_IMPORTS = frozenset({"pandas", "numpy", "math", "statistics", "json", "collections"})
_BLOCKED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "input", "breakpoint", "exit", "quit",
    "os", "sys", "subprocess", "pathlib", "socket", "requests", "httpx", "shutil", "pickle",
})
_SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "max": max, "min": min, "range": range,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "True": True, "False": False, "None": None,
}
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def validate_ast_safety(code: str) -> Tuple[bool, str]:
    """Validate analytical Python snippet via AST whitelist before sandboxed execution."""
    if not code or not code.strip():
        return False, "empty_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_IMPORTS:
                    return False, f"blocked_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_IMPORTS:
                return False, f"blocked_import_from:{node.module}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                return False, f"blocked_dunder_attr:{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id in _BLOCKED_NAMES:
                return False, f"blocked_identifier:{node.id}"
    return True, "ok"


def _strip_code_fences(raw: str) -> str:
    txt = (raw or "").strip()
    m = _CODE_FENCE_RE.search(txt)
    if m:
        return m.group(1).strip()
    return txt


def _df_to_rows(df: pd.DataFrame, limit: int = 50) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    sub = df.head(limit)
    rows: List[Dict[str, Any]] = []
    for rec in sub.to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for k, v in rec.items():
            if pd.isna(v) if not isinstance(v, (list, dict)) else False:
                clean[str(k)] = None
            elif hasattr(v, "item"):
                clean[str(k)] = v.item()
            else:
                clean[str(k)] = v
        rows.append(clean)
    return rows


class TraceAnalyst:
    """Zero-raw-trace SQL + Pandas Data Analyst over indexed workflow telemetry."""

    RECIPES = (
        "cost_pareto", "latency_bottlenecks", "error_clusters",
        "handoff_bloat", "prompt_duplication_audit", "stratified_samples",
        *CONTEXT_RECIPES,
    )

    def __init__(self, index: TraceIndex, workflow_id: str) -> None:
        self.index = index
        self.workflow_id = workflow_id

    def run_recipe(self, recipe_name: str, *, top_k: int = 15) -> Dict[str, Any]:
        """Run deterministic zero-token Python telemetry recipe directly on indexed DataFrames."""
        dfs = self.index.get_dataframes(self.workflow_id)
        if recipe_name in CONTEXT_RECIPES:
            return run_context_recipe(dfs, recipe_name, top_k=top_k)
        df_sp = dfs["df_spans"]
        df_tr = dfs["df_traces"]
        df_nd = dfs["df_nodes"]
        df_fs = dfs["df_field_stats"]

        if recipe_name == "cost_pareto":
            if df_sp.empty:
                return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No span cost data."}
            grp = (
                df_sp.groupby("node_id", as_index=False)
                .agg(calls=("span_id", "count"), total_tokens=("total_tokens", "sum"), total_cost_usd=("cost_usd", "sum"), avg_cost_usd=("cost_usd", "mean"))
                .sort_values("total_cost_usd", ascending=False)
            )
            tot = float(grp["total_cost_usd"].sum())
            grp["cost_share_pct"] = (grp["total_cost_usd"] / tot * 100.0).round(2) if tot > 0 else 0.0
            grp["cum_cost_pct"] = grp["cost_share_pct"].cumsum().round(2)
            rows = _df_to_rows(grp, top_k)
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

        if recipe_name == "latency_bottlenecks":
            if df_sp.empty:
                return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No span latency data."}
            grp = (
                df_sp.groupby("node_id", as_index=False)["latency_ms"]
                .agg(
                    calls="count",
                    mean_ms="mean",
                    p50_ms=lambda s: float(np.percentile(s, 50)),
                    p95_ms=lambda s: float(np.percentile(s, 95)),
                    max_ms="max",
                )
                .sort_values("p95_ms", ascending=False)
                .round(2)
            )
            rows = _df_to_rows(grp, top_k)
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

        if recipe_name == "error_clusters":
            if df_sp.empty:
                return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No spans indexed."}
            errs = df_sp[(df_sp["status"].astype(str).str.lower() != "ok") | (df_sp["error_text"].astype(str).str.len() > 0)]
            if errs.empty:
                ok_rate = round(100.0 * float((df_tr["status"].astype(str).str.upper().isin(["SUCCESS", "OK"])).mean()), 2) if not df_tr.empty else 100.0
                return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": f"Zero span errors ({ok_rate}% trace success)."}
            grp = errs.groupby(["node_id", "error_text"], as_index=False).agg(error_count=("span_id", "count")).sort_values("error_count", ascending=False)
            rows = _df_to_rows(grp, top_k)
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

        if recipe_name == "handoff_bloat":
            if df_fs.empty:
                return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No structured field payload stats."}
            ranked = df_fs.sort_values(["est_tokens", "max_bytes"], ascending=False)
            rows = _df_to_rows(ranked, top_k)
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

        if recipe_name == "prompt_duplication_audit":
            if df_nd.empty:
                return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No nodes indexed."}
            sub = df_nd[df_nd["prompt_tokens"] > 0].sort_values("prompt_tokens", ascending=False)
            rows = _df_to_rows(sub[["node_id", "model_id", "prompt_tokens", "prompt_hash", "source_file"]], top_k)
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

        if recipe_name == "stratified_samples":
            ids = self.index.stratified_sample_trace_ids(self.workflow_id, k=min(top_k, 16))
            sub = df_tr[df_tr["trace_id"].isin(ids)] if not df_tr.empty else df_tr
            rows = _df_to_rows(sub, top_k)
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

        raise ValueError(f"Unknown TraceAnalyst recipe '{recipe_name}'. Valid: {self.RECIPES}")

    @staticmethod
    def _match_recipe_name(question: str) -> Optional[str]:
        q = (question or "").strip().lower()
        if q in TraceAnalyst.RECIPES:
            return q
        # Only auto-dispatch simple canonical recipe questions (leave joins/filters/grouping to LLM sandbox)
        if any(w in q for w in ("group by", "filter", "compare", "where", "correlat", "model", "between")):
            return None
        if "pareto" in q or ("top cost" in q and "by " not in q):
            return "cost_pareto"
        if "bottleneck" in q or "p95 latency" in q:
            return "latency_bottlenecks"
        if "handoff bloat" in q or "largest field" in q:
            return "handoff_bloat"
        if "stratified sample" in q:
            return "stratified_samples"
        return None

    def _execute_sandboxed(self, code: str) -> Tuple[Optional[List[Dict[str, Any]]], str, Optional[str]]:
        safe, reason = validate_ast_safety(code)
        if not safe:
            return None, "", f"ast_security_blocked:{reason}"

        dfs = self.index.get_dataframes(self.workflow_id)
        ns: Dict[str, Any] = {
            "__builtins__": _SAFE_BUILTINS,
            "pd": pd,
            "pandas": pd,
            "np": np,
            "numpy": np,
            "math": math,
            "statistics": statistics,
            "json": json,
            "collections": collections,
            "df_traces": dfs["df_traces"].copy(deep=False),
            "df_spans": dfs["df_spans"].copy(deep=False),
            "df_nodes": dfs["df_nodes"].copy(deep=False),
            "df_edges": dfs["df_edges"].copy(deep=False),
            "df_field_stats": dfs["df_field_stats"].copy(deep=False),
            "result_df": None,
            "result_summary": "",
        }
        try:
            exec(compile(code, "<trace_analyst>", "exec"), ns, ns)
        except Exception as exc:
            return None, "", f"{type(exc).__name__}: {exc}"

        res_df = ns.get("result_df")
        res_sum = str(ns.get("result_summary") or "").strip()
        rows: List[Dict[str, Any]] = []
        if isinstance(res_df, pd.DataFrame):
            rows = _df_to_rows(res_df, limit=50)
        elif isinstance(res_df, pd.Series):
            rows = _df_to_rows(res_df.reset_index(), limit=50)
        elif isinstance(res_df, list):
            rows = [r for r in res_df[:50] if isinstance(r, dict)]

        if not res_sum:
            res_sum = pack_trace_summary(rows) if rows else "Analysis executed with 0 matching rows."
        return rows, res_sum, None

    async def ask(
        self,
        question: str,
        *,
        provider: Optional[BaseLLMProvider] = None,
        model: Optional[str] = None,
        max_retries: int = 1,
    ) -> Dict[str, Any]:
        """
        Answer any analytical question over indexed workflow telemetry:
          - Matches built-in 0-token recipes or offline deterministic summary when `provider is None`
          - Otherwise sends compact schema+profile (`<= 450` tokens) to LLM, executes sandboxed Python,
            and never dumps raw traces into the prompt.
        """
        direct_recipe = self._match_recipe_name(question)
        if direct_recipe is not None:
            res = self.run_recipe(direct_recipe)
            return {
                "question": question,
                "mode": "zero_token_recipe",
                "recipe": direct_recipe,
                "executed_code": "",
                "result_rows": res["rows"],
                "summary_markdown": res["summary"],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "prompt_chars": 0,
            }

        if provider is None:
            # Deterministic offline multi-recipe summary with 0 LLM tokens
            c_res = self.run_recipe("cost_pareto", top_k=5)
            l_res = self.run_recipe("latency_bottlenecks", top_k=5)
            summary = f"{c_res['summary']}\n\n{l_res['summary']}"
            return {
                "question": question,
                "mode": "zero_token_offline",
                "executed_code": "",
                "result_rows": c_res["rows"],
                "summary_markdown": summary,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_usd": 0.0,
                "prompt_chars": 0,
            }

        schema_profile = self.index.schema_and_profile(self.workflow_id)
        sys_msg = (
            "Write concise Pandas Python code querying ONLY the preloaded DataFrames "
            "(`df_traces`, `df_spans`, `df_nodes`, `df_edges`, `df_field_stats`). "
            "Assign a DataFrame to `result_df` and a brief 1-line text summary to `result_summary`. "
            "Output Python code only, zero file/network/os calls."
        )
        usr_msg = f"SCHEMA_PROFILE:\n{schema_profile}\n\nQUESTION: {question}"
        total_pt = 0
        total_ct = 0
        total_cost = 0.0
        prompt_chars = len(sys_msg) + len(usr_msg)
        last_err = ""
        code = ""

        for attempt in range(max_retries + 1):
            cur_usr = usr_msg if attempt == 0 else f"{usr_msg}\n\nPREVIOUS CODE FAILED WITH: {last_err}\nFix the Pandas code."
            req = LLMRequest(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": cur_usr}],
                model=model or getattr(getattr(provider, "settings", None), "openrouter_autofix_model", None),
                temperature=0.0,
                max_tokens=900,
            )
            resp = await provider.complete(req)
            total_pt += resp.usage.prompt_tokens
            total_ct += resp.usage.completion_tokens
            total_cost += resp.usage.estimated_cost_usd
            code = _strip_code_fences(resp.content)
            rows, summary, err = self._execute_sandboxed(code)
            if err is None and rows is not None:
                return {
                    "question": question,
                    "mode": "sandbox_python_analyst",
                    "executed_code": code,
                    "result_rows": rows,
                    "summary_markdown": summary,
                    "prompt_tokens": total_pt,
                    "completion_tokens": total_ct,
                    "cost_usd": round(total_cost, 8),
                    "prompt_chars": prompt_chars,
                }
            last_err = err or "unknown_execution_error"

        return {
            "question": question,
            "mode": "sandbox_python_analyst_error",
            "executed_code": code,
            "result_rows": [],
            "summary_markdown": f"Sandbox execution failed after {max_retries + 1} attempt(s): {last_err}",
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "cost_usd": round(total_cost, 8),
            "prompt_chars": prompt_chars,
            "error": last_err,
        }
