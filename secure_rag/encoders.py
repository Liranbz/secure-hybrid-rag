"""Local encoders. The default is deterministic, not a pretrained semantic model."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol, Sequence

# Small, deliberately transparent concept map for the synthetic benchmark.
_ALIASES = {
    "vacation": "leave", "holiday": "leave", "pto": "leave",
    "password": "credential", "passwords": "credential", "credentials": "credential",
    "reset": "recover", "recovery": "recover", "restore": "recover",
    "laptop": "device", "notebook": "device", "computer": "device",
    "stolen": "missing", "lost": "missing", "theft": "missing",
    "invoice": "billing", "invoices": "billing", "payment": "billing",
    "expenses": "expense", "reimbursement": "expense", "reimburse": "expense",
    "breach": "incident", "compromise": "incident", "compromised": "incident",
    "onboarding": "join", "starter": "join", "newcomer": "join",
    "termination": "offboard", "departure": "offboard", "leaver": "offboard",
    "raise": "compensation", "salary": "compensation", "pay": "compensation",
    "phishing": "deception", "impersonation": "deception", "spoofing": "deception",
    "multi-factor": "mfa", "multifactor": "mfa", "2fa": "mfa",
    "permissions": "access", "authorization": "access",
}
_STOP = set("a an and are as at be by can do for from how i in is it my of on or our should the to what when where which who will with you your".split())


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if w not in _STOP)


def concepts(text: str) -> tuple[str, ...]:
    return tuple(_ALIASES.get(t, t) for t in tokenize(text))


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class ConceptHashEncoder:
    """Signed feature-hashing of concept unigrams and adjacent bigrams.

    Transparent, deterministic and dependency-free. This is a dense lexical/concept
    proxy, not a learned embedding or real-world semantic retrieval benchmark.
    """

    def __init__(self, dimension: int = 512):
        if dimension < 32:
            raise ValueError("dimension must be at least 32")
        self.dimension = dimension

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            tokens = concepts(text)
            features = Counter(tokens)
            features.update(f"{a}::{b}" for a, b in zip(tokens, tokens[1:]))
            vector = [0.0] * self.dimension
            for feature, count in features.items():
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1 if digest[4] & 1 else -1
                weight = 0.35 if "::" in feature else 1.0
                vector[bucket] += sign * weight * (1 + math.log(count))
            norm = math.sqrt(sum(x * x for x in vector))
            vectors.append([x / norm for x in vector] if norm else vector)
        return vectors


class SentenceTransformerEncoder:
    """Optional adapter for a local sentence-transformers model directory.

    No implicit model download: provide a model already installed locally.
    """

    def __init__(self, model_path: str):
        from pathlib import Path
        path = Path(model_path)
        if not path.is_dir():
            raise ValueError("model_path must be an existing local model directory")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the optional 'embeddings' extra first.") from exc
        self.model = SentenceTransformer(str(path), local_files_only=True)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()
