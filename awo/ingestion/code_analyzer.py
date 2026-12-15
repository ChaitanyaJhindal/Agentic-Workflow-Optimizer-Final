"""
Polyglot Code Analyzer Coordinator -> Canonical WorkflowGraph (WorkflowIR).
Delegates Python parsing to `python_parser.py` and TS/JS parsing to `ts_parser.py`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.ingestion.ast_forensics import enrich_graph_with_ast_forensics
from awo.ingestion.parallel_forensics import enrich_graph_with_parallel_forensics
from awo.ingestion.prompt_scanner import scan_prompt_file
from awo.ingestion.python_parser import scan_python_file
from awo.ingestion.shared import SKIP_DIRS
from awo.ingestion.ts_parser import scan_ts_file
from awo.ir.models import AgentNode, DataEdge, WorkflowGraph

_JS_TS_EXTS = frozenset({".ts", ".tsx", ".js", ".mjs", ".jsx", ".cjs"})
_PROMPT_AND_POLYGLOT_EXTS = frozenset({
    ".yaml", ".yml", ".json", ".toml", ".md", ".txt", ".prompt", ".jinja", ".j2",
    ".go", ".java", ".rb", ".rs", ".cs", ".php", ".swift", ".kt",
})


def _scan_ipynb_file(nb_path: Path, rel_path: str) -> Tuple[List[AgentNode], List[DataEdge], Set[str], List[str]]:
    try:
        doc = json.loads(nb_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return [], [], set(), []
    code_lines: List[str] = []
    for cell in doc.get("cells") or []:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source") or []) if isinstance(cell.get("source"), list) else str(cell.get("source") or "")
        for ln in src.splitlines():
            if not ln.lstrip().startswith(("%", "!")):
                code_lines.append(ln)
        code_lines.append("")
    if not any(ln.strip() for ln in code_lines):
        return [], [], set(), []
    with tempfile.TemporaryDirectory(prefix="awo_nb_") as td:
        tmp_py = Path(td) / f"{nb_path.stem}.py"
        tmp_py.write_text("\n".join(code_lines), encoding="utf-8")
        return scan_python_file(tmp_py, rel_path)


class PolyglotCodeAnalyzer:
    """Scans a repository, workflow directory, or single file into canonical WorkflowGraph IR."""

    def analyze_path(self, target_path: str | Path, *, workflow_id: Optional[str] = None) -> WorkflowGraph:
        root = Path(target_path).resolve()
        wf_id = workflow_id or (root.stem if root.is_file() else root.name)

        py_files: List[Path] = []
        ipynb_files: List[Path] = []
        ts_files: List[Path] = []
        prompt_files: List[Path] = []
        manifest_meta: Optional[Dict[str, Any]] = None

        if root.is_file():
            suf = root.suffix.lower()
            if suf == ".py":
                py_files.append(root)
            elif suf == ".ipynb":
                ipynb_files.append(root)
            elif suf in _JS_TS_EXTS:
                ts_files.append(root)
            elif suf in _PROMPT_AND_POLYGLOT_EXTS:
                prompt_files.append(root)
            base_dir = root.parent
        else:
            base_dir = root
            for p in sorted(root.rglob("*")):
                if any(part in SKIP_DIRS for part in p.parts) or not p.is_file():
                    continue
                suf = p.suffix.lower()
                if p.name == "workflow.json" and manifest_meta is None:
                    try:
                        manifest_meta = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                elif suf == ".py":
                    py_files.append(p)
                elif suf == ".ipynb":
                    ipynb_files.append(p)
                elif suf in _JS_TS_EXTS:
                    ts_files.append(p)
                elif suf in _PROMPT_AND_POLYGLOT_EXTS:
                    prompt_files.append(p)

        all_nodes: Dict[str, AgentNode] = {}
        all_edges: List[DataEdge] = []
        fws: Set[str] = set()
        langs: Set[str] = set()
        src_files: List[str] = []
        warnings: List[str] = []

        for py_p in py_files:
            langs.add("python")
            rel = str(py_p.relative_to(base_dir)).replace("\\", "/")
            src_files.append(rel)
            p_nodes, p_edges, p_fws, p_warn = scan_python_file(py_p, rel)
            fws.update(p_fws)
            warnings.extend(p_warn)
            for n in p_nodes:
                if n.node_id not in all_nodes or n.kind == "llm_call":
                    all_nodes[n.node_id] = n
            all_edges.extend(p_edges)

        for nb_p in ipynb_files:
            langs.add("jupyter-python")
            rel = str(nb_p.relative_to(base_dir)).replace("\\", "/")
            src_files.append(rel)
            n_nodes, n_edges, n_fws, n_warn = _scan_ipynb_file(nb_p, rel)
            fws.update(n_fws)
            warnings.extend(n_warn)
            for n in n_nodes:
                if n.node_id not in all_nodes or n.kind == "llm_call":
                    all_nodes[n.node_id] = n
            all_edges.extend(n_edges)

        for ts_p in ts_files:
            langs.add("typescript" if ts_p.suffix in (".ts", ".tsx") else "javascript")
            rel = str(ts_p.relative_to(base_dir)).replace("\\", "/")
            src_files.append(rel)
            t_nodes, t_edges, t_fws = scan_ts_file(ts_p, rel)
            fws.update(t_fws)
            for n in t_nodes:
                all_nodes[n.node_id] = n
            all_edges.extend(t_edges)

        for pr_p in prompt_files:
            rel = str(pr_p.relative_to(base_dir)).replace("\\", "/")
            p_nodes = scan_prompt_file(pr_p, rel)
            if p_nodes:
                src_files.append(rel)
                for n in p_nodes:
                    if n.node_id not in all_nodes:
                        if n.kind != "prompt_template" and n.purity_status is None:
                            n.purity_status = "unknown_opaque"
                        all_nodes[n.node_id] = n
                        fws.add(n.framework)

        if isinstance(manifest_meta, dict):
            self._merge_manifest_metadata(manifest_meta, all_nodes, all_edges)

        enrich_graph_with_ast_forensics(py_files, ts_files, all_nodes, all_edges, base_dir)
        enrich_graph_with_parallel_forensics(py_files, ts_files, prompt_files, all_nodes, all_edges, base_dir)
        final_edges = self._dedupe_edges(all_edges, set(all_nodes))
        for n in all_nodes.values():
            n.dependencies = sorted({e.source_node for e in final_edges if e.target_node == n.node_id})

        incoming = {e.target_node for e in final_edges}
        entry_nodes = sorted([nid for nid in all_nodes if nid not in incoming])

        return WorkflowGraph(
            workflow_id=wf_id,
            name=wf_id,
            root_dir=str(base_dir),
            languages=sorted(langs),
            frameworks_detected=sorted(fws) or sorted(langs),
            nodes=list(all_nodes.values()),
            edges=final_edges,
            entry_nodes=entry_nodes,
            source_files=src_files,
            warnings=warnings,
        )

    @staticmethod
    def _merge_manifest_metadata(
        manifest_meta: Dict[str, Any],
        all_nodes: Dict[str, AgentNode],
        all_edges: List[DataEdge],
    ) -> None:
        base_model = str(manifest_meta.get("baseline_model") or "")
        for ad in manifest_meta.get("agents") or []:
            if not isinstance(ad, dict):
                continue
            aid = str(ad.get("agent_id") or "")
            if not aid:
                continue
            if aid in all_nodes:
                node = all_nodes[aid]
                if ad.get("input_fields") and not node.input_fields:
                    node.input_fields = list(ad["input_fields"])
                if ad.get("output_fields") and not node.output_fields:
                    node.output_fields = list(ad["output_fields"])
                if base_model and node.model.model_id == "openai/gpt-oss-120b":
                    node.model.model_id = base_model
            for dep in ad.get("dependencies") or []:
                all_edges.append(
                    DataEdge(
                        source_node=str(dep),
                        target_node=aid,
                        fields_consumed=list(ad.get("input_fields") or []),
                        edge_kind="data_flow",
                    )
                )

    @staticmethod
    def _dedupe_edges(edges: List[DataEdge], valid_ids: Set[str]) -> List[DataEdge]:
        seen: Dict[Tuple[str, str, str], DataEdge] = {}
        for edge in edges:
            if edge.source_node not in valid_ids or edge.target_node not in valid_ids or edge.source_node == edge.target_node:
                continue
            key = (edge.source_node, edge.target_node, edge.edge_kind)
            if key not in seen:
                seen[key] = edge
            else:
                if edge.condition_expr and not seen[key].condition_expr:
                    seen[key].condition_expr = edge.condition_expr
                seen[key].conditional = seen[key].conditional or edge.conditional
                for f in edge.fields_consumed:
                    if f not in seen[key].fields_consumed:
                        seen[key].fields_consumed.append(f)
        return list(seen.values())
