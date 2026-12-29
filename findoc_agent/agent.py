"""A small agent loop: route -> retrieve (tool) -> answer with citations -> guardrail.

The answer step is extractive (it quotes retrieved sentences) so the demo
needs no LLM key and can never hallucinate beyond the documents. An LLM
call can replace `compose_answer` later; retrieval and citations stay.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .retrieval import HybridIndex, chunk_document

MIN_SCORE = 0.08  # below this, say "not found" instead of guessing


def route(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ("compare", "difference", " vs ", "versus")):
        return "compare"
    if any(w in q for w in ("summar", "overview", "in short")):
        return "summarize"
    return "qa"


def load_index(data_path: str | Path) -> HybridIndex:
    docs = json.loads(Path(data_path).read_text(encoding="utf-8"))
    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc["id"], doc["title"], doc["text"]))
    return HybridIndex(chunks)


def _best_sentences(query: str, chunk_text: str, limit: int = 1) -> list[str]:
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text) if s.strip()]
    ranked = sorted(sentences, key=lambda s: len(terms & set(re.findall(r"[a-z0-9]+", s.lower()))), reverse=True)
    return [s for s in ranked[:limit] if terms & set(re.findall(r"[a-z0-9]+", s.lower()))]


def compose_answer(query: str, hits) -> str:
    lines = []
    for chunk, _score in hits:
        for sentence in _best_sentences(query, chunk.text):
            lines.append(f"- {sentence} {chunk.citation}")
    return "\n".join(lines)


class FinDocAgent:
    def __init__(self, index: HybridIndex):
        self.index = index

    def ask(self, query: str, top_k: int = 3) -> dict:
        intent = route(query)
        hits = self.index.search(query, top_k=top_k)
        if not hits or hits[0][1] < MIN_SCORE:
            return {
                "intent": intent,
                "answer": "I could not find this in the documents, so I will not guess.",
                "sources": [],
                "confidence": hits[0][1] if hits else 0.0,
            }
        return {
            "intent": intent,
            "answer": compose_answer(query, hits),
            "sources": [
                {"citation": c.citation, "title": c.title, "score": s} for c, s in hits
            ],
            "confidence": hits[0][1],
        }
