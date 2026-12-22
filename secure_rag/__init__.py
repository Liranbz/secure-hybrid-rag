"""Permission-aware retrieval and reproducible synthetic evaluation."""

from .core import Corpus, Document, Principal, Retriever, SearchHit, Citation, Answer
from .encoders import ConceptHashEncoder, SentenceTransformerEncoder

__all__ = [
    "Corpus", "Document", "Principal", "Retriever", "SearchHit", "Citation", "Answer",
    "ConceptHashEncoder", "SentenceTransformerEncoder",
]
