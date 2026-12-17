"""E03: TF-IDF retrieval over runbooks (Lewis et al. style retrieve-then-read)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass
class Doc:
    doc_id: str
    text: str


def load_corpus(runbook_dir: Path) -> list[Doc]:
    docs: list[Doc] = []
    for p in sorted(runbook_dir.glob("*.md")):
        docs.append(Doc(doc_id=p.name, text=p.read_text()))
    return docs


def retrieve(query: str, docs: list[Doc], k: int = 2) -> list[tuple[Doc, float]]:
    if not docs:
        return []
    texts = [d.text for d in docs]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform(texts + [query])
    qv = matrix[-1]
    scores = linear_kernel(qv, matrix[:-1]).flatten()
    order = scores.argsort()[::-1][:k]
    return [(docs[i], float(scores[i])) for i in order if scores[i] > 0]


def precision_at_k(retrieved_ids: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return 1.0 if not retrieved_ids[:k] else 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for d in top if d in relevant)
    return hits / min(k, len(relevant))


def load_queries(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def format_rag_context(hits: list[tuple[Doc, float]]) -> str:
    blocks = []
    for doc, score in hits:
        blocks.append(f"[Doc:{doc.doc_id} score={score:.3f}]\n{doc.text.strip()}")
    return "\n\n".join(blocks)