from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .models import Chunk
from .text import cosine, tokenize


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class HashingEmbedder:
    """Deterministic offline baseline. Replace with a retrieval-tuned production adapter."""
    dimensions: int = 384

    @property
    def identity(self) -> str:
        return f"hashing:{self.dimensions}:v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in tokenize(text):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[bucket] += sign
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            vectors.append([x / norm for x in vector])
        return vectors


class DenseIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder = embedder or HashingEmbedder()
        texts = [f"{c.section_title}\n{c.text}\n{' '.join(c.acronym_expansions.values())}" for c in chunks]
        self.vectors = self.embedder.embed(texts)

    def search(self, query: str, allowed: set[int] | None = None, top_k: int = 20) -> list[tuple[int, float]]:
        query_vector = self.embedder.embed([query])[0]
        scores = [(i, cosine(query_vector, vector)) for i, vector in enumerate(self.vectors) if allowed is None or i in allowed]
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:top_k]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.documents = [tokenize(f"{c.section_title} {c.text}") for c in chunks]
        self.term_frequencies = [Counter(doc) for doc in self.documents]
        self.document_frequency: Counter[str] = Counter()
        for doc in self.documents:
            self.document_frequency.update(set(doc))
        self.average_length = sum(map(len, self.documents)) / max(len(self.documents), 1)

    def search(self, query: str, allowed: set[int] | None = None, top_k: int = 20) -> list[tuple[int, float]]:
        terms = tokenize(query)
        total = len(self.documents)
        scored: list[tuple[int, float]] = []
        for index, frequencies in enumerate(self.term_frequencies):
            if allowed is not None and index not in allowed:
                continue
            length_ratio = len(self.documents[index]) / max(self.average_length, 1)
            score = 0.0
            for term in terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                df = self.document_frequency[term]
                idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                score += idf * frequency * (self.k1 + 1) / (frequency + self.k1 * (1 - self.b + self.b * length_ratio))
            scored.append((index, score))
        return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:top_k]


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk.from_dict(json.loads(line)) for line in path.read_text("utf-8").splitlines() if line.strip()]
