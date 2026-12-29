"""Run: python3 demo.py  (then type questions, or press Enter for samples)"""
from pathlib import Path

from findoc_agent.agent import FinDocAgent, load_index

SAMPLES = [
    "What affects my credit score?",
    "Compare mutual funds and fixed deposits",
    "Is entering my UPI PIN safe to receive money?",
    "What is the capital of France?",  # guardrail: not in the documents
]


def main() -> None:
    agent = FinDocAgent(load_index(Path(__file__).parent / "data" / "sample_docs.json"))
    print("FinDoc Agent — hybrid-search RAG over sample finance documents\n")
    for question in SAMPLES:
        result = agent.ask(question)
        print(f"Q: {question}  (intent: {result['intent']}, confidence: {result['confidence']})")
        print(result["answer"])
        print()


if __name__ == "__main__":
    main()
