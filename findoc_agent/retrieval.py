"""Hybrid retrieval: TF-IDF cosine (semantic-ish) + keyword overlap (exact terms).

Pure standard library, so the demo runs anywhere with no API key.
In production this layer is where embeddings + a vector DB (pgvector/Chroma)
and a BM25 index would slot in behind the same interface.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = {
    "the", "a", "an", "is", "are", "what", "how", "does", "do", "of", "to",
    "in", "for", "and", "or", "on", "with", "me", "tell", "about", "please",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str
    index: int

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}#{self.index}]"


def chunk_document(doc_id: str, title: str, text: str, size: int = 70, overlap: int = 1) -> list[Chunk]:
    """Sentence-aware chunking: never cut a sentence in half."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks, current, count, i = [], [], 0, 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > size:
            chunks.append(Chunk(doc_id, title, " ".join(current), i))
            i += 1
            current = current[-overlap:] if overlap else []
            count = sum(len(s.split()) for s in current)
        current.append(sentence)
        count += words
    if current:
        chunks.append(Chunk(doc_id, title, " ".join(current), i))
    return chunks


class HybridIndex:
    """TF-IDF cosine blended with exact keyword coverage."""

    def __init__(self, chunks: list[Chunk], alpha: float = 0.7):
        self.chunks = chunks
        self.alpha = alpha  # weight for TF-IDF; (1-alpha) for keyword coverage
        self._tf = [Counter(tokenize(c.text)) for c in chunks]
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = max(len(chunks), 1)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self._norms = [
            math.sqrt(sum((count * self._idf.get(t, 1.0)) ** 2 for t, count in tf.items())) or 1.0
            for tf in self._tf
        ]

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        q_norm = math.sqrt(sum((c * self._idf.get(t, 1.0)) ** 2 for t, c in q_tf.items())) or 1.0
        scored = []
        for chunk, tf, norm in zip(self.chunks, self._tf, self._norms):
            dot = sum(q_tf[t] * tf.get(t, 0) * self._idf.get(t, 1.0) ** 2 for t in q_tf)
            cosine = dot / (q_norm * norm)
            coverage = sum(1 for t in set(q_tokens) if t in tf) / len(set(q_tokens))
            scored.append((chunk, self.alpha * cosine + (1 - self.alpha) * coverage))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(c, round(s, 4)) for c, s in scored[:top_k] if s > 0]
