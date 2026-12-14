"""
Zero-Token SQL/Pandas Context Forensics Recipes for `TraceAnalyst`.
Executes deterministic 6-bucket attribution, prefix-cache audit, turn-decay audit,
retry blast radius, and branch entropy checks over indexed SQLite DataFrames.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from awo.indexing.budget_packer import pack_trace_summary

CONTEXT_RECIPES = (
    "context_bucket_attribution",
    "prefix_cache_audit",
    "turn_decay_audit",
    "retry_blast_radius",
    "branch_context_entropy",
)


def _to_rows(df: pd.DataFrame, limit: int = 15) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    rows: List[Dict[str, Any]] = []
    for rec in df.head(limit).to_dict(orient="records"):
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


def run_context_recipe(dfs: Dict[str, pd.DataFrame], recipe_name: str, *, top_k: int = 15) -> Dict[str, Any]:
    """Run zero-token Engine 7 forensic SQL/Pandas recipe over indexed DataFrames."""
    df_ctx = dfs.get("df_span_context", pd.DataFrame())
    df_sp = dfs.get("df_spans", pd.DataFrame())

    if recipe_name == "context_bucket_attribution":
        if df_ctx.empty:
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No span context stats indexed."}
        grp = (
            df_ctx.groupby("node_id", as_index=False)
            .agg(
                calls=("span_id", "count"),
                static=("static_tokens", "mean"),
                schemas_tools=("schema_tool_tokens", "mean"),
                rag=("rag_tokens", "mean"),
                history=("history_tokens", "mean"),
                runtime_data=("data_tool_output_tokens", "mean"),
                retry=("retry_feedback_tokens", "mean"),
            )
            .round(1)
        )
        grp["total"] = (grp["static"] + grp["schemas_tools"] + grp["rag"] + grp["history"] + grp["runtime_data"] + grp["retry"]).round(1)
        grp = grp.sort_values("total", ascending=False)
        rows = _to_rows(grp, top_k)
        return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

    if recipe_name == "prefix_cache_audit":
        if df_sp.empty:
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No spans indexed."}
        merged = df_sp.merge(df_ctx[["span_id", "cache_control_wired"]], on="span_id", how="left") if not df_ctx.empty else df_sp.assign(cache_control_wired=0)
        grp = (
            merged.groupby("node_id", as_index=False)
            .agg(
                calls=("span_id", "count"),
                mean_prompt_tokens=("prompt_tokens", "mean"),
                mean_cached_tokens=("cached_tokens", "mean"),
                unique_prompt_hashes=("prompt_hash", "nunique"),
                cache_control_wired=("cache_control_wired", "max"),
            )
            .round(2)
        )
        grp["cache_hit_ratio"] = (grp["mean_cached_tokens"] / grp["mean_prompt_tokens"].clip(lower=1)).round(3)
        grp = grp.sort_values("mean_prompt_tokens", ascending=False)
        rows = _to_rows(grp, top_k)
        return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

    if recipe_name == "turn_decay_audit":
        if df_ctx.empty or df_ctx["session_id"].dropna().empty:
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No multi-turn session spans indexed."}
        grp = (
            df_ctx.dropna(subset=["session_id"])
            .groupby(["node_id", "session_id"], as_index=False)
            .agg(
                turns=("turn_index", "nunique"),
                max_turn=("turn_index", "max"),
                mean_history_tokens=("history_tokens", "mean"),
                max_history_tokens=("history_tokens", "max"),
                mean_noise_ratio=("structural_noise_ratio", "mean"),
            )
            .round(3)
            .sort_values("max_history_tokens", ascending=False)
        )
        rows = _to_rows(grp, top_k)
        return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

    if recipe_name == "retry_blast_radius":
        if df_sp.empty:
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No spans indexed."}
        merged = df_sp.merge(df_ctx[["span_id", "attempt_index", "retry_feedback_tokens"]], on="span_id", how="left") if not df_ctx.empty else df_sp.assign(attempt_index=0, retry_feedback_tokens=0)
        grp = (
            merged.groupby("node_id", as_index=False)
            .agg(
                total_calls=("span_id", "count"),
                retry_calls=("attempt_index", lambda s: int((pd.to_numeric(s, errors="coerce").fillna(0) > 0).sum())),
                error_calls=("status", lambda s: int((s.astype(str).str.lower() != "ok").sum())),
                retry_prompt_tokens=("prompt_tokens", "sum"),
            )
            .sort_values(["retry_calls", "error_calls"], ascending=False)
        )
        rows = _to_rows(grp, top_k)
        return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

    if recipe_name == "branch_context_entropy":
        if df_ctx.empty or df_ctx["branch_label"].dropna().empty:
            return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": [], "summary": "No branch-labeled spans indexed."}
        grp = (
            df_ctx.dropna(subset=["branch_label"])
            .groupby(["node_id", "branch_label"], as_index=False)
            .agg(
                calls=("span_id", "count"),
                mean_schema_tool_tokens=("schema_tool_tokens", "mean"),
                mean_rag_tokens=("rag_tokens", "mean"),
                mean_history_tokens=("history_tokens", "mean"),
                mean_data_tokens=("data_tool_output_tokens", "mean"),
            )
            .round(1)
            .sort_values(["node_id", "calls"], ascending=[True, False])
        )
        rows = _to_rows(grp, top_k)
        return {"recipe": recipe_name, "mode": "zero_token_recipe", "rows": rows, "summary": pack_trace_summary(rows)}

    raise ValueError(f"Unknown context recipe '{recipe_name}'.")
