"""RAG retrieval and groundedness metrics: Precision@K, Recall@K, MRR, citation & abstention."""

from typing import Any


def compute_rag_retrieval_metrics(
    retrieved_doc_lists: list[list[str]],
    expected_doc_lists: list[list[str]],
    k: int = 4,
) -> dict[str, Any]:
    """Compute Precision@K, Recall@K, and Mean Reciprocal Rank (MRR) at document level."""
    if len(retrieved_doc_lists) != len(expected_doc_lists) or not retrieved_doc_lists:
        raise ValueError("retrieved_doc_lists and expected_doc_lists must be non-empty and equal length.")

    precisions: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []

    for retrieved, expected in zip(retrieved_doc_lists, expected_doc_lists):
        top = retrieved[:k]
        expected_set = set(expected)
        relevant_in_top = sum(1 for doc in top if doc in expected_set)
        unique_relevant_in_top = len(set(top) & expected_set)

        precisions.append(relevant_in_top / len(top) if top else 0.0)
        recalls.append(unique_relevant_in_top / len(expected_set) if expected_set else 0.0)

        rr = 0.0
        for rank, doc in enumerate(top, start=1):
            if doc in expected_set:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    n = len(retrieved_doc_lists)
    return {
        "k": k,
        "queries": n,
        "precision_at_k": round(sum(precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
    }
