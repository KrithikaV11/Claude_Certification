"""RAG evaluation metrics computed against a bundled, predefined Q&A benchmark."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from src.chunker import chunk_document
from src.embeddings import DenseEmbedder
from src.governance import score_groundedness
from src.pdf_processor import extract_pdf
from src.rag import generate_answer
from src.retriever import HybridRetriever
from src.sample_corpus import build_sample_documents

QA_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "qa_dataset.json"
)

_METRIC_WEIGHTS = {
    "context_precision": 0.15,
    "context_recall": 0.15,
    "answer_relevance": 0.15,
    "faithfulness": 0.2,
    "citation_accuracy": 0.15,
    "retrieval_hit_rate": 0.2,
}


def load_qa_dataset(path: Path | None = None) -> list[dict]:
    with open(path or QA_DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_benchmark_retriever(embedder: DenseEmbedder | None = None) -> HybridRetriever:
    chunks = []
    for name, data in build_sample_documents():
        doc = extract_pdf(data, name)
        chunks.extend(chunk_document(doc))
    return HybridRetriever(chunks, embedder=embedder)


def _avg(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def evaluate(
    llm_call: Callable[[str, str], str] | None = None,
    k: int = 5,
    qa_dataset: list[dict] | None = None,
    retriever: HybridRetriever | None = None,
) -> dict:
    """Runs the full RAG pipeline over the bundled Q&A set and computes metrics."""
    qa_dataset = qa_dataset if qa_dataset is not None else load_qa_dataset()
    retriever = retriever or build_benchmark_retriever()
    embedder = retriever.embedder

    precisions: list[float] = []
    recalls: list[float] = []
    hit_rates: list[float] = []
    citation_hits: list[float] = []
    relevances: list[float] = []
    groundedness_scores: list[float] = []
    latencies: list[float] = []

    for item in qa_dataset:
        result = generate_answer(item["question"], retriever, llm_call=llm_call, k=k)
        latencies.append(result.latency_seconds)

        if item.get("expect_fallback"):
            groundedness_scores.append(1.0 if result.fallback else 0.0)
            continue

        target_key = (item["expected_document"], item["expected_page"])
        retrieved = retriever.search(item["question"], k=k)
        retrieved_keys = [(r.chunk.document_name, r.chunk.page_number) for r in retrieved]

        hit = 1.0 if target_key in retrieved_keys else 0.0
        hit_rates.append(hit)
        recalls.append(hit)
        matches = sum(1 for key in retrieved_keys if key == target_key)
        precisions.append(matches / len(retrieved_keys) if retrieved_keys else 0.0)

        cited_keys = {(c["document_name"], c["page_number"]) for c in result.citations}
        citation_hits.append(1.0 if target_key in cited_keys else 0.0)

        if result.fallback:
            groundedness_scores.append(0.0)  # should have answered but didn't
        else:
            context_text = " ".join(r.chunk.text for r in result.used_chunks)
            groundedness_scores.append(score_groundedness(result.answer, context_text))

        q_vec = embedder.encode([item["question"]])[0]
        a_vec = embedder.encode([result.answer])[0]
        relevances.append(float(np.dot(q_vec, a_vec)))

    metrics = {
        "context_precision": _avg(precisions),
        "context_recall": _avg(recalls),
        "answer_relevance": _avg(relevances),
        "faithfulness": _avg(groundedness_scores),
        "citation_accuracy": _avg(citation_hits),
        "retrieval_hit_rate": _avg(hit_rates),
        "hallucination_rate": 1.0 - _avg(groundedness_scores),
        "avg_latency_seconds": _avg(latencies),
    }
    overall = sum(metrics[name] * weight for name, weight in _METRIC_WEIGHTS.items())
    metrics["overall_score"] = round(overall * 100, 1)
    return metrics
