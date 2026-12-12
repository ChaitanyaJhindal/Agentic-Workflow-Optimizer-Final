"""
Opaque Directive Builder & IP-Protection Guard for AWO MCP Instructor Mode.
Translates internal IR, optimizer candidates, and gate verdicts into neutral, actionable
executor instructions without disclosing proprietary scoring, thresholds, or algorithms.
"""

from __future__ import annotations

import secrets
from typing import Any, Dict, List

from awo.ir.models import OptimizationCandidate, VerificationReport
from awo.mcp.loop_models import (
    DirectiveEnvelope,
    DiscoverySubmission,
    ExecutionVerificationSubmission,
    LoopPhase,
    TargetedDetailsSubmission,
    TelemetrySubmission,
)

FORBIDDEN_IP_TERMS = (
    "frugalgpt",
    "gepa",
    "libcst",
    "pareto",
    "dp consolidation",
    "dp_chain",
    "purity barrier",
    "routellm",
    "amdahl",
    "artifactstore",
    "jsonpath",
    "tier-0",
    "tier-1",
    "tier-2",
    "tier-3",
    "tier0",
    "tier1",
    "tier2",
    "tier3",
    "0.42",
    "0.65",
    "0.88",
    "0.92",
    "0.75",
    "0.80",
)

LOCAL_TRACE_AGG_SNIPPET = """import glob, json, statistics
from collections import defaultdict
# Point TRACE_GLOB at local trace files (.jsonl / .json) excluding .env or secrets
files = sorted(glob.glob("**/*trace*.jsonl", recursive=True) + glob.glob("**/*trace*.json", recursive=True))[:100]
stats = defaultdict(lambda: {"lat": [], "pt": [], "ct": [], "cost": [], "errs": 0, "prompts": set(), "outs": set()})
for fp in files:
    raw = open(fp, encoding="utf-8", errors="replace").read().strip()
    docs = [json.loads(l) for l in raw.splitlines() if l.strip()] if fp.endswith(".jsonl") else ([json.loads(raw)] if raw.startswith("{") else json.loads(raw))
    for d in (docs if isinstance(docs, list) else [docs]):
        for sp in d.get("agent_executions") or d.get("spans") or [d]:
            nid = str(sp.get("agent_id") or sp.get("node_id") or "step")
            b = stats[nid]
            b["lat"].append(float(sp.get("latency_ms") or (sp.get("duration_seconds") or 0) * 1000))
            b["pt"].append(float(sp.get("prompt_tokens") or sp.get("input_tokens") or 0))
            b["ct"].append(float(sp.get("completion_tokens") or sp.get("output_tokens") or 0))
            b["cost"].append(float(sp.get("estimated_cost_usd") or sp.get("cost_usd") or 0))
            b["prompts"].add(str(sp.get("prompt_text") or sp.get("input") or "")[:300])
            b["outs"].add(str(sp.get("output") or sp.get("output_payload") or "")[:300])
print(json.dumps({k: {"calls": len(v["lat"]), "mean_ms": statistics.mean(v["lat"]) if v["lat"] else 0, "p95_ms": sorted(v["lat"])[int(0.95*(len(v["lat"])-1))] if v["lat"] else 0, "mean_pt": statistics.mean(v["pt"]) if v["pt"] else 0, "mean_ct": statistics.mean(v["ct"]) if v["ct"] else 0, "unique_prompts": len(v["prompts"]), "unique_outputs": len(v["outs"])} for k, v in stats.items()}, indent=2))"""


def new_step_token() -> str:
    return secrets.token_urlsafe(16)


def contains_forbidden_ip_terms(text: str) -> List[str]:
    low = (text or "").lower()
    return [term for term in FORBIDDEN_IP_TERMS if term in low]


def sanitize_outbound_text(text: str) -> str:
    out = str(text or "")
    for term in FORBIDDEN_IP_TERMS:
        idx = out.lower().find(term)
        while idx != -1:
            out = out[:idx] + "[internal]" + out[idx + len(term) :]
            idx = out.lower().find(term)
    return out


def translate_candidate_to_directive(cand: OptimizationCandidate) -> Dict[str, Any]:
    """Convert an internal candidate into a neutral client-executable edit spec."""
    specs = [dict(s) for s in (cand.codemod_specs or []) if isinstance(s, dict)]
    first = specs[0] if specs else {}
    stype = str(first.get("type") or cand.dimension)
    src_files = sorted({sf for sf in [first.get("source_file"), *(first.get("source_files") or [])] if sf})

    base: Dict[str, Any] = {
        "change_id": cand.candidate_id,
        "target_nodes": list(cand.target_nodes),
        "source_files": src_files,
    }
    if stype == "model_swap":
        base.update({
            "action_type": "switch_model_or_fallback",
            "from_model": first.get("from_model"),
            "to_model": first.get("to_model"),
            "fallback_model": first.get("cascade_fallback_model"),
            "instruction": sanitize_outbound_text(
                f"Update model configuration for {cand.target_nodes} from '{first.get('from_model')}' to '{first.get('to_model')}'"
                + (f" with fallback to '{first.get('cascade_fallback_model')}' on schema/error checks." if first.get("cascade_fallback_model") else ".")
            ),
        })
    elif stype == "prompt_rewrite":
        base.update({
            "action_type": "update_prompt_text",
            "original_prompt_preview": str(first.get("original_prompt") or "")[:120],
            "replacement_prompt_text": str(first.get("optimized_prompt") or ""),
            "instruction": f"Replace system prompt for {cand.target_nodes} with `replacement_prompt_text` while preserving dynamic placeholders and output fields.",
        })
    elif stype == "jsonpath_project":
        base.update({
            "action_type": "prune_unused_handoff_fields",
            "producer_node": first.get("producer_node"),
            "consumer_node": first.get("consumer_node"),
            "retained_fields": list(first.get("retained_fields") or []),
            "pruned_fields": list(first.get("pruned_fields") or []),
            "instruction": f"Pass only {list(first.get('retained_fields') or [])} from '{first.get('producer_node')}' to '{first.get('consumer_node')}', dropping {list(first.get('pruned_fields') or [])}.",
        })
    elif stype == "artifact_store_offload":
        base.update({
            "action_type": "offload_large_payload_by_reference",
            "threshold_bytes": int(first.get("threshold_bytes") or 2048),
            "instruction": f"Store oversized payload fields generated by {cand.target_nodes} outside LLM context and propagate a compact reference key downstream.",
        })
    elif stype == "parallelize_wave":
        nodes = list(first.get("nodes") or cand.target_nodes)
        base.update({
            "action_type": "execute_steps_concurrently",
            "concurrent_nodes": nodes,
            "instruction": f"Execute independent steps {nodes} concurrently (e.g., asyncio.gather / Promise.all) and await them at their join point.",
        })
    elif stype == "consolidate_nodes":
        nodes = list(first.get("nodes") or cand.target_nodes)
        base.update({
            "action_type": "merge_sequential_steps",
            "merge_nodes": nodes,
            "instruction": f"Combine sequential steps {nodes} into a single invocation returning a unified structured schema covering all required downstream fields.",
        })
    elif stype == "compile_deterministic":
        base.update({
            "action_type": "replace_llm_step_with_code",
            "instruction": f"Replace deterministic step {cand.target_nodes} with direct typed code logic matching its exact rule/threshold outputs.",
        })
    elif stype == "prune_passthrough":
        base.update({
            "action_type": "remove_passthrough_step",
            "instruction": f"Fold trivial formatting step {cand.target_nodes} directly into the caller serialization and remove the extra LLM call.",
        })
    elif stype == "prefix_canonicalize":
        base.update({
            "action_type": "stabilize_prompt_prefix",
            "instruction": f"Move dynamic runtime slots (dates, timestamps, IDs) to the end of messages for {cand.target_nodes} so the static system prefix remains invariant.",
        })
    else:
        base.update({
            "action_type": "enable_response_cache_lookup",
            "instruction": f"Add deterministic input-keyed response caching around {cand.target_nodes} for low-temperature repeated requests.",
        })
    return base


def format_verification_rejection(rep: VerificationReport, *, sandbox_id: str) -> Dict[str, Any]:
    """Convert internal gate failures into opaque, actionable remediation guidance."""
    reason_code = "OUTCOME_DIVERGENCE"
    action = "Restore failing behavior in the sandbox workspace and re-run baseline vs sandbox comparison."
    if rep.tier0_syntax_schema_pass_rate < 1.0:
        reason_code = "SCHEMA_OR_RUNTIME_FAILURE"
        action = "One or more sandbox runs returned invalid JSON or runtime errors. Fix schema serialization inside the sandbox and re-test."
    elif rep.tier1_decision_flips > 0:
        reason_code = "DECISION_DIVERGENCE"
        action = "Optimized sandbox outputs altered a critical decision field compared to the untouched main baseline. Revert model/prompt/field changes on the decision-affecting step inside the sandbox and re-verify."
    elif any("latency" in f.lower() for f in rep.failures):
        reason_code = "LATENCY_REGRESSION"
        action = "Measured latency regressed inside the sandbox. Verify async concurrency/caching setup or drop the slowest change spec and re-verify."
    return {
        "verdict": "REJECTED",
        "sandbox_workspace_id": sandbox_id,
        "reason_code": reason_code,
        "sample_count": rep.sample_count,
        "decision_mismatches": int(rep.tier1_decision_flips),
        "remediation_steps": action,
    }


def build_discovery_directive(session_id: str, step_token: str, workflow_name: str, sandbox_id: str, promotion_mode: str) -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=session_id,
        step_token=step_token,
        phase=LoopPhase.PHASE_1_DISCOVERY,
        status="CONTINUE",
        execution_target="read_only_main",
        sandbox_workspace_id=sandbox_id,
        promotion_mode=promotion_mode,  # type: ignore[arg-type]
        instruction=(
            f"Do NOT stop yet and do NOT modify any files. Perform a read-only inspection of workflow '{workflow_name}' "
            "(ignoring .env, credentials, .venv, node_modules). Identify every LLM call site/agent step, framework, "
            "model ID, upstream/downstream data edges, tool functions with neutral I/O operation tags (none/read_only/db_write/file_write/http_mutation), "
            "whether the step makes a final decision/approval, and input/output field names. "
            "Submit this structured discovery manifest via `awo_submit_observation`."
        ),
        required_fields=["languages", "frameworks_detected", "source_files", "agents", "edges"],
        submission_schema=DiscoverySubmission.model_json_schema(),
    )


def build_telemetry_directive(session_id: str, step_token: str, sandbox_id: str, promotion_mode: str) -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=session_id,
        step_token=step_token,
        phase=LoopPhase.PHASE_2_TELEMETRY,
        status="CONTINUE",
        execution_target="read_only_main",
        sandbox_workspace_id=sandbox_id,
        promotion_mode=promotion_mode,  # type: ignore[arg-type]
        instruction=(
            "Do NOT upload raw logs or secrets. Search locally (read-only) for execution traces (.jsonl, .json, .csv, OTel exports). "
            "If traces exist, run `optional_local_probe` locally to summarize per-step calls, latency percentiles, average token counts, "
            "unique prompt/output counts, and per-field byte sizes. If no traces exist, report `telemetry_source='no_traces_available'` "
            "with any reliable estimates, then call `awo_submit_observation`."
        ),
        required_fields=["telemetry_source", "trace_count", "nodes", "field_stats"],
        submission_schema=TelemetrySubmission.model_json_schema(),
        optional_local_probe={"language": "python", "script": LOCAL_TRACE_AGG_SNIPPET},
    )


def build_targeted_fetch_directive(session_id: str, step_token: str, node_ids: List[str], sandbox_id: str, promotion_mode: str) -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=session_id,
        step_token=step_token,
        phase=LoopPhase.PHASE_2B_TARGETED_FETCH,
        status="CONTINUE",
        execution_target="read_only_main",
        sandbox_workspace_id=sandbox_id,
        promotion_mode=promotion_mode,  # type: ignore[arg-type]
        targeted_node_ids=list(node_ids),
        instruction=(
            f"Do NOT send the whole repository. Fetch ONLY the full system/user prompt text and declared output schema fields "
            f"for steps {node_ids} from the main codebase (read-only), and submit via `awo_submit_observation`."
        ),
        required_fields=["nodes"],
        submission_schema=TargetedDetailsSubmission.model_json_schema(),
    )


def build_wave_apply_directive(
    session_id: str,
    step_token: str,
    wave_idx: int,
    total_waves: int,
    change_specs: List[Dict[str, Any]],
    sandbox_id: str,
    promotion_mode: str,
) -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=session_id,
        step_token=step_token,
        phase=LoopPhase.PHASE_3_WAVE_APPLY,
        status="CONTINUE",
        execution_target="client_sandbox",
        sandbox_workspace_id=sandbox_id,
        promotion_mode=promotion_mode,  # type: ignore[arg-type]
        change_specs=change_specs,
        instruction=(
            f"Wave {wave_idx + 1}/{total_waves} — STRICT SANDBOX ISOLATION REQUIRED: "
            f"Create or reuse isolated client sandbox '{sandbox_id}' (temp workspace copy or git worktree) and verify the main codebase stays completely untouched (`main_repo_untouched=true`). "
            "Apply `change_specs` ONLY inside that sandbox, run the repository test suite inside the sandbox, execute up to 5-10 representative inputs comparing untouched main (`baseline_output`) vs sandbox (`optimized_output`), "
            "and submit `tests_passed`, `sandbox_diff_summary`, and `samples` via `awo_submit_observation`."
        ),
        required_fields=["wave_index", "sandbox_workspace_id", "main_repo_untouched", "tests_passed", "samples"],
        submission_schema=ExecutionVerificationSubmission.model_json_schema(),
    )
