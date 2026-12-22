"""Offline ranking metrics, ACL audits and extractive citation checks."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .core import Corpus, Document, Method, Principal, Retriever

DATA_PATH = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class QueryCase:
    id: str
    principal: Principal
    query: str
    relevant_ids: frozenset[str]


def load_fixture(path: Path = DATA_PATH) -> tuple[Corpus, tuple[QueryCase, ...]]:
    with (path / "documents.json").open(encoding="utf-8") as f:
        documents = [Document(d["id"], d["tenant"], frozenset(d["roles"]), d["title"], d["text"])
                     for d in json.load(f)]
    with (path / "queries.json").open(encoding="utf-8") as f:
        cases = tuple(QueryCase(q["id"], Principal(q["tenant"], frozenset(q["roles"])),
                                q["query"], frozenset(q["relevant_ids"]))
                      for q in json.load(f))
    corpus = Corpus(documents)
    for case in cases:
        if any(not corpus.can_read(case.principal, did) for did in case.relevant_ids):
            raise ValueError(f"Unauthorized qrel for case {case.id}")
    return corpus, cases


def ranking_metrics(ranked: list[str], relevant: frozenset[str], *, k: int) -> dict[str, float | None]:
    if k < 1:
        raise ValueError("k must be positive")
    if len(set(ranked)) != len(ranked):
        raise ValueError("Ranking contains duplicates")
    if not relevant:
        return {"recall": None, "precision": None, "mrr": None, "ndcg": None}
    observed = ranked[:k]
    gains = [int(d in relevant) for d in observed]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "recall": sum(gains) / len(relevant),
        "precision": sum(gains) / k,
        "mrr": next((1 / (i + 1) for i, g in enumerate(gains) if g), 0.),
        "ndcg": sum(g / math.log2(i + 2) for i, g in enumerate(gains)) / ideal,
    }


def evaluate(retriever: Retriever, cases: Iterable[QueryCase], *, method: Method, k: int) -> dict:
    rows = []
    for case in cases:
        hits = retriever.search(case.principal, case.query, method=method, k=k)
        ids = [h.document.id for h in hits]
        answer = retriever.answer(case.principal, case.query, hits)
        citation_ids = [c.source_id for c in answer.citations]
        sources = {d.id: d for d in retriever.corpus.authorized(case.principal)}
        rows.append({
            "id": case.id, "tenant": case.principal.tenant, "roles": sorted(case.principal.roles),
            "query": case.query, "relevant": sorted(case.relevant_ids),
            "hits": [{"id": h.document.id, "title": h.document.title, "score": h.score,
                      "bm25_rank": h.bm25_rank, "vector_rank": h.vector_rank}
                     for h in hits],
            "citations": [asdict(c) for c in answer.citations],
            "abstained": answer.abstained,
            "relevant_citation": bool(set(citation_ids) & case.relevant_ids),
            "citation_precision": (sum(d in case.relevant_ids for d in citation_ids) / len(citation_ids)
                                   if citation_ids else None),
            "retrieval_acl_violations": sum(d not in sources for d in ids),
            "citation_acl_violations": sum(d not in sources for d in citation_ids),
            "quote_mismatches": sum(c.source_id not in sources or c.quote not in sources[c.source_id].text
                                    for c in answer.citations),
            **ranking_metrics(ids, case.relevant_ids, k=k),
        })
    if not rows:
        raise ValueError("Need at least one evaluation case")
    answerable = [r for r in rows if r["relevant"]]
    unanswerable = [r for r in rows if not r["relevant"]]
    score = {name: sum(r[name] for r in answerable) / len(answerable) if answerable else None
             for name in ("recall", "precision", "mrr", "ndcg")}
    score.update({
        "answerable_cases": len(answerable), "unanswerable_cases": len(unanswerable),
        "abstention_rate_unanswerable": (sum(r["abstained"] for r in unanswerable) / len(unanswerable)
                                        if unanswerable else None),
        "relevant_citation_rate": (sum(r["relevant_citation"] for r in answerable) / len(answerable)
                                   if answerable else None),
        "answerable_coverage": (sum(not r["abstained"] for r in answerable) / len(answerable)
                                if answerable else None),
        "retrieval_acl_violations": sum(r["retrieval_acl_violations"] for r in rows),
        "citation_acl_violations": sum(r["citation_acl_violations"] for r in rows),
        "quote_mismatches": sum(r["quote_mismatches"] for r in rows),
    })
    return {"method": method, "k": k, "summary": score, "cases": rows}
