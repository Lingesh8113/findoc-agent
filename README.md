# FinDoc Agent — Hybrid-Search RAG with Citations

A small, working Retrieval-Augmented Generation (RAG) agent over finance
documents. It routes each question, retrieves with **hybrid search**
(TF-IDF cosine + exact keyword coverage), answers **only from the
documents**, cites every sentence, and refuses to guess when the answer
is not in the documents.

Built as a learning prototype by Lingesh N (Associate AI & ML Engineer,
working on LLM/RAG systems at STS Fintech). Pure Python standard library —
no API key, no installs.

## Run it

```bash
python3 demo.py
python3 -m unittest discover -s tests -v
```

## How it works

1. **Chunking** — sentence-aware chunks with 1-sentence overlap, so no
   sentence is ever cut in half (`findoc_agent/retrieval.py`).
2. **Hybrid retrieval** — `score = 0.7 × TF-IDF cosine + 0.3 × keyword
   coverage`. Keyword coverage catches exact terms (EMI, SIP, UPI PIN)
   that pure semantic search can miss.
3. **Agent routing** — questions are classified as `qa`, `compare`, or
   `summarize` before retrieval (`findoc_agent/agent.py`).
4. **Cited answers** — every answer sentence carries a citation like
   `[credit-score#0]` pointing at its source chunk.
5. **No-guess guardrail** — if the best retrieval score is below a
   threshold, the agent says it does not know instead of hallucinating.

## Honest status / next steps

- Prototype: sample documents, extractive answers (no LLM generation yet).
- Next: replace TF-IDF with embeddings + pgvector, add an LLM answer
  step grounded in retrieved chunks, and evaluate recall@k on a labelled
  question set.
