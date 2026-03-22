"""
metrics.py — Evaluation metrics: Recall@K and NDCG@K with graded relevance.

This module provides two key metrics:
  1. **Recall@K** — evaluates the retrieval stage.
     "Of all the items the user actually clicked, how many appear in the
     top-K retrieved candidates?"

  2. **NDCG@K** — evaluates the ranking stage.
     Uses *graded relevance* (2026 best practice) instead of binary:
       • Long-dwell click   → relevance 3.0
       • Medium-dwell click → relevance 2.0
       • Short-dwell click  → relevance 1.0
       • Impression, no click → relevance 0.0

     When dwell-time is unavailable (as in MIND), all clicks default
     to relevance 1.0, degrading gracefully to binary NDCG.

Usage:
    from evaluation.metrics import recall_at_k, ndcg_at_k, evaluate_pipeline

    # Recall@K for retrieval
    recall = recall_at_k(retrieved_ids, ground_truth_clicked_ids, k=100)

    # NDCG@K for ranking
    ndcg = ndcg_at_k(ranked_ids, relevance_map, k=10)
"""

from __future__ import annotations

import logging
import math

import numpy as np
from sklearn.metrics import roc_auc_score

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Dwell-time → graded relevance mapping
# ─────────────────────────────────────────────────────────────────────
# MIND doesn't provide dwell-time, but this mapping can be used when
# it is available (e.g., in production logs).

DWELL_TIME_GRADES = {
    "skip": 0.0,  # impressed but not clicked
    "short": 1.0,  # click with < 10s dwell
    "medium": 2.0,  # click with 10–30s dwell
    "long": 3.0,  # click with > 30s dwell
}


def dwell_to_relevance(dwell_seconds: float | None, clicked: bool) -> float:
    """
    Maps a click event and its dwell time to a graded relevance score.

    When `dwell_seconds` is None (not available, typical for MIND dataset),
    any click intuitively maps to a generic 1.0 relevance.

    Args:
        dwell_seconds (float | None): The amount of time the user spent on the article, in seconds.
        clicked (bool): Whether the user clicked the article or not.

    Returns:
        float: The continuous graded relevance score.
    """
    if not clicked:
        return 0.0
    if dwell_seconds is None:
        return 1.0  # binary fallback
    if dwell_seconds < 10:
        return DWELL_TIME_GRADES["short"]
    if dwell_seconds < 30:
        return DWELL_TIME_GRADES["medium"]
    return DWELL_TIME_GRADES["long"]


# ─────────────────────────────────────────────────────────────────────
# Recall@K — retrieval stage evaluation
# ─────────────────────────────────────────────────────────────────────
def recall_at_k(
    retrieved_ids: list[str],
    ground_truth_ids: set[str],
    k: int = 100,
) -> float:
    """
    Calculates the fraction of ground-truth items that appear in the top-K retrieved list.

    Args:
        retrieved_ids (list[str]): Ordered list of candidate IDs outputted from retrieval.
        ground_truth_ids (set[str]): Set of IDs representing items the user actually clicked.
        k (int, optional): The ranking cutoff for considering a hit. Defaults to 100.

    Returns:
        float: The Recall@K score ∈ [0, 1]. Returns 0.0 if there are no ground truth items.
    """
    if not ground_truth_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = top_k & ground_truth_ids
    return len(hits) / len(ground_truth_ids)


# ─────────────────────────────────────────────────────────────────────
# NDCG@K — ranking stage evaluation
# ─────────────────────────────────────────────────────────────────────
def _dcg(relevances: list[float], k: int) -> float:
    """
    Calculates the Discounted Cumulative Gain (DCG) up to position k.

    Args:
        relevances (list[float]): List of continuous relevance scores.
        k (int): Position cutoff.

    Returns:
        float: The computed DCG scalar value.
    """
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)  # i+2 because positions are 1-indexed
    return dcg


def ndcg_at_k(
    ranked_ids: list[str],
    relevance_map: dict[str, float],
    k: int = 10,
) -> float:
    """
    Calculates the Normalized Discounted Cumulative Gain (NDCG) at position K.

    Args:
        ranked_ids (list[str]): Ordered list of item IDs as ranked by the model.
        relevance_map (dict[str, float]): A mapping `item_id -> graded_relevance`.
                                          Items absent from the map are assumed 0.0 relevance.
        k (int, optional): Cutoff position ranking evaluation. Defaults to 10.

    Returns:
        float: The NDCG@K score ∈ [0, 1]. Returns 0.0 if the ideal ranking guarantees 0 DCG.
    """
    # Actual DCG from the model's ranking
    actual_rels = [relevance_map.get(nid, 0.0) for nid in ranked_ids[:k]]
    actual_dcg = _dcg(actual_rels, k)

    # Ideal DCG from the best possible ranking
    ideal_rels = sorted(relevance_map.values(), reverse=True)[:k]
    ideal_dcg = _dcg(ideal_rels, k)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def auc_score(labels: list[float], scores: list[float]) -> float:
    """
    Computes the standard ROC-AUC score with a safe fallback for degenerate inputs.

    Args:
        labels (list[float]): A list of ground truth labels (binary 0.0 or 1.0).
        scores (list[float]): A list of predicted probabilities or unnormalized scores.

    Returns:
        float: The ROC-AUC score. Returns 0.5 whenever AUC is mathematically undefined
               (e.g., when all labels belong to a single class).
    """
    if not labels or len(labels) != len(scores):
        return 0.5
    try:
        return float(roc_auc_score(labels, scores))
    except ValueError:
        return 0.5


def mrr_at_k(
    ranked_ids: list[str],
    relevance_map: dict[str, float],
    k: int | None = None,
) -> float:
    """
    Calculates the Mean Reciprocal Rank (MRR) for a single ranked list.

    Finds the rank position of the first relevant item (relevance > 0.0)
    and returns 1 / rank.

    Args:
        ranked_ids (list[str]): Ordered list of candidate IDs.
        relevance_map (dict[str, float]): Dictionary mapping ID to a relevance score.
        k (int | None, optional): Measurement cutoff limit. Defaults to testing all available IDs.

    Returns:
        float: MRR score. Returns 0.0 if there is no relevant item in the top-k.
    """
    limit = k if k is not None else len(ranked_ids)
    for i, nid in enumerate(ranked_ids[:limit], start=1):
        if relevance_map.get(nid, 0.0) > 0:
            return 1.0 / i
    return 0.0


# ─────────────────────────────────────────────────────────────────────
# End-to-end evaluation across impressions
# ─────────────────────────────────────────────────────────────────────
def evaluate_impressions(
    impressions: list[dict],
    retrieval_fn=None,
    ranking_fn=None,
    recall_k: int = 100,
    ndcg_k: int = 10,
) -> dict[str, float]:
    """
    Evaluates end-to-end recommendation performance (Recall@K, NDCG@K) across multiple impressions.

    Each impression dict should define the user's historical actions context and items.
    Example impression format:
        {
            "user_history": ["N123", ...],
            "clicked":      ["N456", ...],
            "impressed":    ["N456", "N789", ...],     # all shown items
            "dwell_times":  {"N456": 25.0, ...},       # optional graded proxy
        }

    Args:
        impressions (list[dict]): A list of impression data structures.
        retrieval_fn (Callable, optional):
            Function handling signature `fn(user_history: list[str]) -> list[str]`.
            Expected to return ordered candidate IDs from the retrieval stage.
        ranking_fn (Callable, optional):
            Function handling signature `fn(candidates: list[str], user_history: list[str]) -> list[str]`.
            Expected to return a re-ordered list of candidate IDs.
        recall_k (int, optional): Cutoff measurement for retrieval recall metric. Defaults to 100.
        ndcg_k (int, optional): Cutoff measurement for NDGC ranking metric. Defaults to 10.

    Returns:
        dict[str, float]: A dictionary containing averaged 'recall@K', 'ndcg@K', and 'num_impressions'.
    """
    recall_scores: list[float] = []
    ndcg_scores: list[float] = []

    for imp in impressions:
        clicked = set(imp["clicked"])
        dwell_times = imp.get("dwell_times", {})

        # ── retrieval evaluation ──
        if retrieval_fn is not None:
            retrieved = retrieval_fn(imp["user_history"])
            r = recall_at_k(retrieved, clicked, k=recall_k)
            recall_scores.append(r)

        # ── ranking evaluation ──
        if ranking_fn is not None:
            # The ranking function re-orders the retrieved candidates
            candidates = (
                retrieval_fn(imp["user_history"]) if retrieval_fn else imp["impressed"]
            )
            ranked = ranking_fn(candidates, imp["user_history"])

            # Build graded relevance map
            rel_map: dict[str, float] = {}
            for nid in imp["impressed"]:
                is_clicked = nid in clicked
                dwell = dwell_times.get(nid, None)
                rel_map[nid] = dwell_to_relevance(dwell, is_clicked)

            n = ndcg_at_k(ranked, rel_map, k=ndcg_k)
            ndcg_scores.append(n)

    results: dict[str, float] = {
        "num_impressions": len(impressions),
    }
    if recall_scores:
        results[f"recall@{recall_k}"] = float(np.mean(recall_scores))
    if ndcg_scores:
        results[f"ndcg@{ndcg_k}"] = float(np.mean(ndcg_scores))

    return results


# ─────────────────────────────────────────────────────────────────────
# Convenience: build relevance map from MIND behaviors
# ─────────────────────────────────────────────────────────────────────
def build_relevance_from_mind_impression(
    impression_str: str,
) -> tuple[list[str], dict[str, float]]:
    """
    Parses a combined MIND impression string into candidate IDs and a structured relevance map.

    MIND datasets usually represent strings as `"N123-1 N456-0"`. In absence of dwell-time,
    the label converts to a pseudo binary threshold mapping (clicked items are 1.0, otherwise 0.0).

    Args:
        impression_str (str): Complete space-separated string of news interaction pairs.

    Returns:
        tuple[list[str], dict[str, float]]: A tuple containing the list of parsed
                                            item candidate IDs, and a dict translating
                                            those candidates to relevance scores.
    """
    impressed: list[str] = []
    rel_map: dict[str, float] = {}
    for pair in impression_str.split():
        parts = pair.split("-")
        if len(parts) != 2:
            continue
        nid, label = parts
        impressed.append(nid)
        rel_map[nid] = 1.0 if label == "1" else 0.0
    return impressed, rel_map
