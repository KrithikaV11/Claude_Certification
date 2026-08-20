import re

from src.evaluation import evaluate, load_qa_dataset


def _stub_llm(system_prompt, user_prompt):
    match = re.search(r"<excerpt[^>]*>\n(.*?)\n</excerpt>", user_prompt, re.DOTALL)
    return match.group(1) if match else "No answer."


def test_qa_dataset_loads():
    dataset = load_qa_dataset()
    assert len(dataset) == 5
    assert any(item["expect_fallback"] for item in dataset)


def test_evaluate_returns_metrics_in_valid_ranges():
    metrics = evaluate(llm_call=_stub_llm)

    for key in (
        "context_precision",
        "context_recall",
        "answer_relevance",
        "faithfulness",
        "citation_accuracy",
        "retrieval_hit_rate",
        "hallucination_rate",
    ):
        assert 0.0 <= metrics[key] <= 1.0, f"{key}={metrics[key]} out of range"

    assert metrics["avg_latency_seconds"] >= 0.0
    assert 0.0 <= metrics["overall_score"] <= 100.0
    # Distinct-vocabulary corpus: retrieval should find the right page most of the time.
    assert metrics["retrieval_hit_rate"] >= 0.5
