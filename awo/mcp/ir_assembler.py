"""
Server-side IR Assembler converting opaque Executor observations into canonical `WorkflowGraph`,
`WorkflowStats`, and lightweight synthetic `ExecutionTrace` descriptors for AWO's 6 optimizers.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

from awo.ingestion.correlator import _compute_critical_path
from awo.ingestion.shared import build_prompt_template, classify_purity_tri_state, classify_tool_purity, is_validation_name
from awo.mcp.context_probes import hydrate_context_forensics
from awo.mcp.parallel_directives import hydrate_parallel_forensics
from awo.ir.models import (
    AgentNode,
    DataEdge,
    ExecutionTrace,
    ModelConfig,
    NodeTelemetryStats,
    SpanRecord,
    ToolSpec,
    WorkflowGraph,
    WorkflowStats,
)
from awo.mcp.loop_models import (
    AgentDiscoveryObservation,
    DiscoverySubmission,
    TargetedDetailsSubmission,
    TelemetrySubmission,
)
from awo.optimizers.prompt_opt import count_tokens
from awo.providers.base import estimate_cost_usd

_MUTATING_OPS = frozenset({"db_write", "file_write", "http_mutation", "external_side_effect"})


def _tool_specs_and_purity(ag: AgentDiscoveryObservation) -> Tuple[List[ToolSpec], bool, str]:
    specs: List[ToolSpec] = []
    all_pure = True
    has_unknown = False
    for t in ag.tools:
        ops = set(t.io_operations or [])
        mutating = ops & _MUTATING_OPS
        if mutating:
            specs.append(ToolSpec(name=t.name, description=t.description, is_pure=False, side_effects=sorted(mutating)))
            all_pure = False
        elif ops <= {"none", "read_only"} and ops:
            specs.append(ToolSpec(name=t.name, description=t.description, is_pure=True, side_effects=[]))
        elif "unknown" in ops:
            specs.append(ToolSpec(name=t.name, description=t.description, is_pure=True, side_effects=[]))
            has_unknown = True
        else:
            inferred = classify_tool_purity(t.name)
            inferred.description = t.description
            if not inferred.is_pure:
                all_pure = False
            elif classify_purity_tri_state(t.name) == "unknown_opaque":
                has_unknown = True
            specs.append(inferred)
    tri = "known_impure" if not all_pure else ("unknown_opaque" if has_unknown else "verified_pure")
    return specs, all_pure, tri


def assemble_workflow_graph(
    workflow_id: str,
    discovery: DiscoverySubmission,
    details: Optional[TargetedDetailsSubmission] = None,
) -> WorkflowGraph:
    """Assemble `WorkflowGraph` from coding-agent observations while inferring gate/purity flags privately."""
    detail_map = {d.node_id: d for d in (details.nodes if details else [])}
    nodes: Dict[str, AgentNode] = {}
    edges: List[DataEdge] = []

    for ag in discovery.agents:
        det = detail_map.get(ag.node_id)
        sys_p = (det.system_prompt if det and det.system_prompt is not None else None) or (
            ag.system_prompt if ag.system_prompt is not None else ag.system_prompt_prefix
        )
        usr_p = (det.user_prompt_template if det and det.user_prompt_template is not None else None) or ag.user_prompt_template

        in_fields = list(dict.fromkeys([*ag.input_fields, *(det.additional_input_fields if det else [])]))
        out_fields = list(dict.fromkeys([*ag.output_fields, *(det.additional_output_fields if det else [])]))
        schema_fields = list(dict.fromkeys(det.output_schema_fields if det else out_fields))

        pt = build_prompt_template(
            system_prompt=sys_p,
            user_prompt=usr_p,
            role=ag.role_summary or ag.label or None,
            output_fields=schema_fields,
        )
        for slot in ag.dynamic_slot_names:
            if slot not in pt.dynamic_slot_names:
                pt.dynamic_slot_names.append(slot)
        if sys_p or usr_p:
            pt.estimated_prompt_tokens = count_tokens(f"{sys_p}\n{usr_p}".strip())

        tool_specs, all_pure, tri_purity = _tool_specs_and_purity(ag)
        is_gate = bool(ag.makes_final_decision) or is_validation_name(ag.node_id, f"{ag.label} {ag.role_summary}")

        nodes[ag.node_id] = AgentNode(
            node_id=ag.node_id,
            label=ag.label or ag.node_id,
            framework=ag.framework or (discovery.frameworks_detected[0] if discovery.frameworks_detected else "python"),
            kind=ag.kind,
            model=ModelConfig(
                provider=ag.provider or "groq",
                model_id=ag.model_id or "openai/gpt-oss-120b",
                temperature=ag.temperature,
                max_tokens=ag.max_tokens,
            ),
            prompt=pt,
            tools=tool_specs,
            dependencies=list(ag.dependencies),
            input_fields=in_fields,
            output_fields=out_fields,
            source_file=ag.source_file,
            start_line=ag.start_line,
            end_line=ag.end_line,
            pure_computation=all_pure,
            purity_status=tri_purity,
            is_validation_gate=is_gate,
            metadata={"has_full_prompt": bool(ag.system_prompt or (det and det.system_prompt)), "context_forensics": dict(ag.context_forensics or {})},
        )
        for dep in ag.dependencies:
            edges.append(DataEdge(source_node=dep, target_node=ag.node_id, fields_consumed=in_fields))

    all_obs_edges = list(discovery.edges) + (list(details.extra_edges) if details else [])
    seen_edges = {(e.source_node, e.target_node): e for e in edges}
    for e in all_obs_edges:
        if e.source_node not in nodes or e.target_node not in nodes or e.source_node == e.target_node:
            continue
        key = (e.source_node, e.target_node)
        if key in seen_edges:
            for f in e.fields_consumed:
                if f not in seen_edges[key].fields_consumed:
                    seen_edges[key].fields_consumed.append(f)
            seen_edges[key].conditional = seen_edges[key].conditional or e.conditional
        else:
            de = DataEdge(
                source_node=e.source_node,
                target_node=e.target_node,
                fields_consumed=list(e.fields_consumed),
                conditional=e.conditional,
            )
            seen_edges[key] = de
            edges.append(de)

    valid_edges = [e for e in seen_edges.values() if e.source_node in nodes and e.target_node in nodes]
    for nid, node in nodes.items():
        node.dependencies = sorted({e.source_node for e in valid_edges if e.target_node == nid})
    incoming = {e.target_node for e in valid_edges}
    entry_nodes = sorted(nid for nid in nodes if nid not in incoming)

    return WorkflowGraph(
        workflow_id=workflow_id,
        name=workflow_id,
        languages=list(discovery.languages),
        frameworks_detected=list(discovery.frameworks_detected) or list(discovery.languages) or ["python"],
        nodes=list(nodes.values()),
        edges=valid_edges,
        entry_nodes=entry_nodes,
        source_files=list(discovery.source_files),
    )


def assemble_workflow_stats_and_traces(
    graph: WorkflowGraph,
    telemetry: TelemetrySubmission,
) -> Tuple[WorkflowStats, List[ExecutionTrace]]:
    """Build `WorkflowStats` + minimal synthetic `ExecutionTrace` stubs from compact telemetry summaries."""
    nmap = graph.node_map()
    tel_map = {n.node_id: n for n in telemetry.nodes}
    resolved_costs: Dict[str, float] = {}
    for nid, node in nmap.items():
        nt = tel_map.get(nid)
        if nt is None:
            continue
        c_val = nt.mean_cost_usd
        if c_val <= 0 and (nt.mean_prompt_tokens > 0 or nt.mean_completion_tokens > 0):
            m_id = (nt.observed_models[0] if nt.observed_models else None) or node.model.model_id
            c_val = estimate_cost_usd(m_id, int(nt.mean_prompt_tokens), int(nt.mean_completion_tokens))
        resolved_costs[nid] = max(0.0, float(c_val))

    total_node_cost = sum(resolved_costs.values())
    node_stats: Dict[str, NodeTelemetryStats] = {}
    lat_for_cpm: Dict[str, float] = {}
    weighted_pref_sum = 0.0
    weighted_pref_den = 0.0

    for nid, node in nmap.items():
        nt = tel_map.get(nid)
        pt_len = len(node.prompt.system_prompt) + len(node.prompt.user_prompt_template)
        pref_ratio = round(min(1.0, node.prompt.static_prefix_chars / max(1, pt_len)), 3) if node.prompt.static_prefix_chars else 0.0
        if nt is None:
            node_stats[nid] = NodeTelemetryStats(
                node_id=nid,
                prefix_cacheable_ratio=pref_ratio,
                observed_models=[node.model.model_id] if node.model.model_id else [],
            )
            lat_for_cpm[nid] = 500.0
            continue

        if nt.mean_prompt_tokens > 0 and nt.cached_tokens_avg > 0:
            pref_ratio = round(min(1.0, nt.cached_tokens_avg / nt.mean_prompt_tokens), 3)

        det_score = 0.0
        if nt.call_count >= 2 and nt.unique_output_count is not None and nt.unique_output_count >= 1:
            det_score = round(max(0.0, min(1.0, 1.0 - (nt.unique_output_count - 1) / max(1, nt.call_count - 1))), 3)

        mean_cost = resolved_costs.get(nid, 0.0)
        share = round((mean_cost / max(1e-9, total_node_cost)) * 100.0, 2) if total_node_cost > 0 else 0.0
        mean_tot = round(nt.mean_prompt_tokens + nt.mean_completion_tokens, 2)
        node_stats[nid] = NodeTelemetryStats(
            node_id=nid,
            call_count=nt.call_count,
            mean_latency_ms=nt.mean_latency_ms,
            p50_latency_ms=nt.p50_latency_ms or nt.mean_latency_ms,
            p95_latency_ms=nt.p95_latency_ms or nt.mean_latency_ms,
            mean_prompt_tokens=nt.mean_prompt_tokens,
            mean_completion_tokens=nt.mean_completion_tokens,
            mean_total_tokens=mean_tot,
            mean_cost_usd=round(mean_cost, 8),
            cost_share_pct=share,
            prefix_cacheable_ratio=pref_ratio,
            output_determinism_score=det_score,
            observed_models=list(nt.observed_models) or ([node.model.model_id] if node.model.model_id else []),
        )
        lat_for_cpm[nid] = nt.mean_latency_ms if nt.mean_latency_ms > 0 else 100.0
        weighted_pref_sum += pref_ratio * max(1.0, nt.mean_prompt_tokens)
        weighted_pref_den += max(1.0, nt.mean_prompt_tokens)

    cpm_nodes, cpm_ms = _compute_critical_path(graph, lat_for_cpm)
    wf_lat = telemetry.mean_latency_ms or sum(lat_for_cpm.values())
    wf_tok = telemetry.mean_tokens or sum(ns.mean_total_tokens for ns in node_stats.values())
    wf_cost = telemetry.mean_cost_usd or sum(ns.mean_cost_usd for ns in node_stats.values())

    stats = WorkflowStats(
        workflow_id=graph.workflow_id,
        trace_count=telemetry.trace_count,
        successful_traces=telemetry.successful_traces or telemetry.trace_count,
        mean_latency_ms=round(wf_lat, 3),
        p95_latency_ms=round(telemetry.p95_latency_ms or wf_lat, 3),
        mean_tokens=round(wf_tok, 2),
        mean_cost_usd=round(wf_cost, 8),
        critical_path_nodes=cpm_nodes,
        critical_path_latency_ms=cpm_ms,
        prefix_cacheable_ratio=round(weighted_pref_sum / weighted_pref_den, 3) if weighted_pref_den > 0 else 0.0,
        node_stats=node_stats,
    )

    synthetic_traces = _synthesize_stat_traces(telemetry, graph, resolved_costs=resolved_costs)
    hydrate_context_forensics(telemetry, graph, synthetic_traces)
    hydrate_parallel_forensics(telemetry, graph)
    return stats, synthetic_traces


def _synthesize_stat_traces(
    telemetry: TelemetrySubmission,
    graph: WorkflowGraph,
    *,
    resolved_costs: Optional[Dict[str, float]] = None,
) -> List[ExecutionTrace]:
    """Synthesize tiny compact `SpanRecord` stubs purely from aggregate stats (zero raw traces over MCP)."""
    if not telemetry.nodes and not telemetry.field_stats:
        return []
    nmap = graph.node_map()
    oversized_by_node: Dict[str, Dict[str, str]] = {}
    for fs in telemetry.field_stats:
        if fs.max_bytes >= 1024:
            oversized_by_node.setdefault(fs.node_id, {})[fs.field_name] = "X" * min(fs.max_bytes, 4096)

    rep_count = max(1, min(10, telemetry.trace_count or 4))
    traces: List[ExecutionTrace] = []
    for idx in range(rep_count):
        spans: List[SpanRecord] = []
        for nt in telemetry.nodes:
            uniq = max(1, min(rep_count, nt.unique_prompt_count or rep_count))
            bucket = idx if idx < uniq else 0
            sig = hashlib.sha1(f"{nt.node_id}:{bucket}".encode("utf-8")).hexdigest()[:12]
            node = nmap.get(nt.node_id)
            spans.append(
                SpanRecord(
                    span_id=f"syn_{idx}_{nt.node_id}",
                    node_id=nt.node_id,
                    model_id=(nt.observed_models[0] if nt.observed_models else (node.model.model_id if node else None)),
                    latency_ms=nt.mean_latency_ms,
                    prompt_tokens=int(nt.mean_prompt_tokens),
                    completion_tokens=int(nt.mean_completion_tokens),
                    total_tokens=int(nt.mean_prompt_tokens + nt.mean_completion_tokens),
                    cached_tokens=int(nt.cached_tokens_avg),
                    cost_usd=resolved_costs.get(nt.node_id, nt.mean_cost_usd) if resolved_costs else nt.mean_cost_usd,
                    prompt_text=f"prompt_cluster_{nt.node_id}_{sig}",
                    output_payload=oversized_by_node.get(nt.node_id) if idx == 0 else None,
                    status="ok",
                )
            )
        traces.append(ExecutionTrace(trace_id=f"stat_{idx}", workflow_id=graph.workflow_id, source_format="generic", spans=spans))
    return traces


def identify_targeted_fetch_nodes(graph: WorkflowGraph, stats: WorkflowStats) -> List[str]:
    """Identify high-impact nodes missing full prompt text or output schemas for conditional Phase 2b fetch."""
    targets: List[str] = []
    for node in graph.nodes:
        if node.kind == "deterministic":
            continue
        ns = stats.node_stats.get(node.node_id)
        has_full = bool(node.metadata.get("has_full_prompt"))
        high_spend = bool(ns and (ns.cost_share_pct >= 15.0 or ns.mean_prompt_tokens >= 180 or ns.mean_latency_ms >= 800.0))
        missing_io = not node.output_fields and node.kind in ("llm_call", "agent")
        if not has_full and (high_spend or missing_io or len(node.prompt.system_prompt) >= 60):
            targets.append(node.node_id)
    return targets[:8]
