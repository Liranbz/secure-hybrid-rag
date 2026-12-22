"""Secure-before-search BM25, vector retrieval, RRF and extractive answers."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from .encoders import ConceptHashEncoder, Encoder, concepts, tokenize

Method = Literal["bm25", "vector", "hybrid"]


@dataclass(frozen=True)
class Principal:
    tenant: str
    roles: frozenset[str]

    def __post_init__(self):
        if not self.tenant or not self.roles or "*" in self.roles:
            raise ValueError("Principal needs a verified tenant and explicit roles")


@dataclass(frozen=True)
class Document:
    id: str
    tenant: str
    roles: frozenset[str]
    title: str
    text: str

    def __post_init__(self):
        if not self.id or not self.tenant or not self.roles or not self.text.strip():
            raise ValueError("Document ID, tenant, ACL and text are required")

    def visible_to(self, principal: Principal) -> bool:
        return self.tenant == principal.tenant and (
            "*" in self.roles or bool(self.roles & principal.roles)
        )

    @property
    def searchable_text(self) -> str:
        return f"{self.title} {self.title} {self.text}"


class Corpus:
    def __init__(self, documents: Iterable[Document]):
        self._documents = tuple(documents)
        if len({d.id for d in self._documents}) != len(self._documents):
            raise ValueError("Duplicate document ID")

    def authorized(self, principal: Principal) -> tuple[Document, ...]:
        """Only these documents can reach an encoder, index or answer stage."""
        return tuple(d for d in self._documents if d.visible_to(principal))

    def can_read(self, principal: Principal, document_id: str) -> bool:
        return any(d.id == document_id and d.visible_to(principal) for d in self._documents)


@dataclass(frozen=True)
class SearchHit:
    document: Document
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


@dataclass(frozen=True)
class Citation:
    source_id: str
    title: str
    quote: str


@dataclass(frozen=True)
class Answer:
    citations: tuple[Citation, ...]

    @property
    def abstained(self) -> bool:
        return not self.citations


def bm25(query: str, docs: Sequence[Document], *, k1: float = 1.5, b: float = .75) -> dict[str, float]:
    """Okapi BM25 computed entirely from the authorized corpus."""
    if not docs:
        return {}
    terms = [Counter(tokenize(d.searchable_text)) for d in docs]
    query_terms = sorted(set(tokenize(query)))  # Stable floating-point summation order.
    df = Counter(t for tf in terms for t in tf)
    lengths = [sum(tf.values()) for tf in terms]
    average_length = sum(lengths) / len(docs) or 1.
    scores = {}
    for doc, tf, length in zip(docs, terms, lengths):
        score = 0.
        for term in query_terms:
            freq = tf[term]
            if not freq:
                continue
            idf = math.log(1 + (len(docs) - df[term] + .5) / (df[term] + .5))
            score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * length / average_length))
        scores[doc.id] = score
    return scores


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Encoder returned inconsistent vector dimensions")
    an = math.sqrt(sum(x*x for x in a))
    bn = math.sqrt(sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / (an * bn) if an and bn else 0.


def _rank(scores: dict[str, float], limit: int, threshold: float) -> list[str]:
    return sorted((key for key in scores if scores[key] > threshold),
                  key=lambda key: (-scores[key], key))[:limit]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], *, constant: int = 60) -> dict[str, float]:
    """Unweighted RRF: sum 1/(constant + rank) over participating ranked lists."""
    if constant < 1:
        raise ValueError("RRF constant must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        if len(ranking) != len(set(ranking)):
            raise ValueError("Duplicate document ID in ranking")
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = scores.get(document_id, 0.) + 1. / (constant + rank)
    return scores


class Retriever:
    def __init__(self, corpus: Corpus, encoder: Encoder | None = None):
        self.corpus = corpus
        self.encoder = encoder if encoder is not None else ConceptHashEncoder()

    def search(self, principal: Principal, query: str, *, method: Method = "hybrid",
               k: int = 5, candidate_pool: int = 20, rrf_constant: int = 60) -> tuple[SearchHit, ...]:
        if method not in ("bm25", "vector", "hybrid"):
            raise ValueError("Unknown method")
        if k < 1 or candidate_pool < k:
            raise ValueError("Require 1 <= k <= candidate_pool")
        authorized = self.corpus.authorized(principal)
        if not authorized or not tokenize(query):
            return ()
        doc_by_id = {d.id: d for d in authorized}
        lexical = bm25(query, authorized) if method != "vector" else {}
        dense = {}
        if method != "bm25":
            vectors = self.encoder.encode([query, *(d.searchable_text for d in authorized)])
            if len(vectors) != len(authorized) + 1:
                raise ValueError("Encoder returned an incorrect number of vectors")
            dense = {doc.id: _cosine(vectors[0], vec) for doc, vec in zip(authorized, vectors[1:])}
        lexical_rank = _rank(lexical, candidate_pool, 0.)
        dense_rank = _rank(dense, candidate_pool, .08)
        ranks_a = {key: rank for rank, key in enumerate(lexical_rank, 1)}
        ranks_b = {key: rank for rank, key in enumerate(dense_rank, 1)}
        if method == "hybrid":
            scores = reciprocal_rank_fusion([lexical_rank, dense_rank], constant=rrf_constant)
            ranking = _rank(scores, k, 0.)
        else:
            scores = lexical if method == "bm25" else dense
            ranking = (lexical_rank if method == "bm25" else dense_rank)[:k]
        # Defense in depth: never serialize a hit without an explicit ACL check.
        return tuple(SearchHit(doc_by_id[key], scores[key], ranks_a.get(key), ranks_b.get(key))
                     for key in ranking if self.corpus.can_read(principal, key))

    def answer(self, principal: Principal, query: str, hits: Iterable[SearchHit],
               *, max_citations: int = 2) -> Answer:
        """Return direct source quotes only; no free-form generation or external calls."""
        if max_citations < 1:
            raise ValueError("max_citations must be positive")
        query_concepts = set(concepts(query))
        authorized = {doc.id: doc for doc in self.corpus.authorized(principal)}
        citations = []
        seen = set()
        for hit in hits:
            # Reload the immutable authorized source rather than trusting hit content.
            doc = authorized.get(hit.document.id)
            if doc is None or doc.id in seen:
                continue
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.text) if s.strip()]
            overlaps = [len(query_concepts & set(concepts(s))) for s in sentences]
            if not overlaps or max(overlaps) == 0:
                continue
            quote = sentences[overlaps.index(max(overlaps))]
            citations.append(Citation(doc.id, doc.title, quote))
            seen.add(doc.id)
            if len(citations) >= max_citations:
                break
        return Answer(tuple(citations))
