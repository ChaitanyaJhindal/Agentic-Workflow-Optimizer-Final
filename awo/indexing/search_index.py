"""
Hybrid Inverted-Symbol + TF-IDF Cosine Search Index over Workflow Nodes, Files & Spans.
Retrieves strictly Top-K relevant artifacts instead of flooding LLM prompts with whole repos.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from awo.ir.models import ExecutionTrace, WorkflowGraph

_TOK_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> Set[str]:
    low = (text or "").lower()
    raw = set(re.findall(r"[a-z0-9_.-]{2,}", low))
    sub = set(_TOK_RE.findall(low))
    return {t for t in (raw | sub) if len(t) >= 2}


class HybridSearchIndex:
    """Fast CPU-only hybrid search combining inverted symbol lookup (30%) + TF-IDF cosine (70%)."""

    def __init__(self) -> None:
        self._docs: List[Dict[str, Any]] = []
        self._inverted: Dict[str, Set[int]] = defaultdict(set)
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None

    def build(
        self,
        graph: WorkflowGraph,
        traces: List[ExecutionTrace] | None = None,
    ) -> int:
        """Index nodes, source files, and observed trace errors compactly."""
        self._docs = []
        self._inverted.clear()

        err_by_node: Dict[str, Set[str]] = defaultdict(set)
        for tr in traces or []:
            for sp in tr.spans:
                if sp.error:
                    err_by_node[sp.node_id].add(sp.error[:160])

        for n in graph.nodes:
            errs = sorted(err_by_node.get(n.node_id, set()))[:3]
            tools = [t.name for t in n.tools]
            summary = (
                f"node:{n.node_id} label:{n.label} framework:{n.framework} kind:{n.kind} "
                f"model:{n.model.model_id} file:{n.source_file} tools:{' '.join(tools)} "
                f"in:{' '.join(n.input_fields)} out:{' '.join(n.output_fields)} "
                f"role:{n.prompt.role or ''} goal:{n.prompt.goal or ''} errors:{' '.join(errs)}"
            )
            doc = {
                "item_id": n.node_id,
                "kind": "node",
                "source_file": n.source_file,
                "model_id": n.model.model_id,
                "framework": n.framework,
                "search_text": summary,
                "snippet": f"{n.node_id} ({n.framework}/{n.model.model_id}) [{n.source_file}:{n.start_line}]",
            }
            idx = len(self._docs)
            self._docs.append(doc)
            for tok in _tokenize(summary):
                self._inverted[tok].add(idx)

        corpus = [d["search_text"] for d in self._docs]
        if corpus:
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
                self._matrix = vec.fit_transform(corpus)
                self._vectorizer = vec
            except ValueError:
                self._vectorizer = None
                self._matrix = None
        return len(self._docs)

    def query(self, text: str, *, top_k: int = 8) -> List[Dict[str, Any]]:
        """Return Top-K matching workflow artifacts ranked by 70% TF-IDF + 30% exact token overlap."""
        if not self._docs:
            return []
        q_tokens = _tokenize(text)
        inv_hits: Dict[int, float] = defaultdict(float)
        if q_tokens:
            for tok in q_tokens:
                for idx in self._inverted.get(tok, ()):
                    inv_hits[idx] += 1.0
            for idx in list(inv_hits):
                inv_hits[idx] = min(1.0, inv_hits[idx] / len(q_tokens))

        cos_scores = [0.0] * len(self._docs)
        if self._vectorizer is not None and self._matrix is not None and text.strip():
            try:
                q_vec = self._vectorizer.transform([text])
                sims = cosine_similarity(q_vec, self._matrix)[0]
                cos_scores = [float(x) for x in sims]
            except ValueError:
                pass

        ranked: List[Dict[str, Any]] = []
        for idx, doc in enumerate(self._docs):
            score = 0.70 * cos_scores[idx] + 0.30 * inv_hits.get(idx, 0.0)
            ranked.append({
                "item_id": doc["item_id"],
                "kind": doc["kind"],
                "source_file": doc["source_file"],
                "model_id": doc["model_id"],
                "framework": doc["framework"],
                "score": round(score, 4),
                "snippet": doc["snippet"],
            })

        ranked.sort(key=lambda d: (-d["score"], d["item_id"]))
        return ranked[: max(1, int(top_k))]
