import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg
from ranking.cross_encoder import CrossEncoderRanker
from evaluation.metrics import (
    build_relevance_from_mind_impression,
    ndcg_at_k,
    mrr_at_k,
    auc_score,
)


def evaluate_cross_encoder(max_impressions: int = 500):
    """
    Evaluates the Cross-Encoder model's re-ranking performance using evaluation metrics.

    Simulates the re-ranking of top retrieval candidates across a subset of
    developer impressions and computes average AUC, MRR, metrics.

    Args:
        max_impressions (int, optional): The maximum number of user impressions to evaluate.
                                         Defaults to 500 to keep evaluation runtime manageable.
    """
    print(f"Evaluating Cross-Encoder on {max_impressions} dev impressions...")

    # 1. Load Data
    proc = cfg.processed_dir
    beb_path = proc / "behaviors_dev.parquet"
    news_path = proc / "news_parsed.parquet"

    behaviors = pd.read_parquet(beb_path)
    news_df = pd.read_parquet(news_path)

    # Fast title lookup
    title_map = dict(zip(news_df["news_id"], news_df["title"]))

    # 2. Load Model
    ce_ranker = CrossEncoderRanker()

    # 3. Metrics Storage
    all_auc = []
    all_mrr = []
    all_ndcg5 = []
    all_ndcg10 = []

    count = 0
    for _, row in behaviors.iterrows():
        if count >= max_impressions:
            break

        history_ids = row["history"] if row["history"] is not None else []
        imp_str = row["impressions"]
        if not imp_str:
            continue

        cand_ids, rel_map = build_relevance_from_mind_impression(imp_str)
        if sum(rel_map.values()) == 0:
            continue  # Skip impressions with no positive clicks

        # Formulate Query: Last 3 history titles
        recent_hist = history_ids[-3:]
        hist_titles = [title_map.get(nid, "") for nid in recent_hist]
        query = "User recently read: " + " | ".join(t for t in hist_titles if t)

        # Formulate Documents
        cand_titles = [title_map.get(nid, "") for nid in cand_ids]

        # Predict
        scores = ce_ranker.rerank(query, cand_titles)

        # Sort candidates by score
        scored = list(zip(cand_ids, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        ranked_ids = [nid for nid, _ in scored]

        # Labels aligned with original candidate order for AUC
        labels = [rel_map.get(nid, 0.0) for nid in cand_ids]

        # Evaluate
        try:
            auc = auc_score(labels, scores)
            all_auc.append(auc)
        except Exception:
            pass

        mrr = mrr_at_k(ranked_ids, rel_map)
        all_mrr.append(mrr)

        ndcg5 = ndcg_at_k(ranked_ids, rel_map, k=5)
        all_ndcg5.append(ndcg5)

        ndcg10 = ndcg_at_k(ranked_ids, rel_map, k=10)
        all_ndcg10.append(ndcg10)

        count += 1
        if count % 100 == 0:
            print(f"Processed {count}/{max_impressions} impressions...")

    # Compile metrics
    metrics = {
        "Impressions": count,
        "AUC": float(np.mean(all_auc)) if all_auc else 0.0,
        "MRR": float(np.mean(all_mrr)) if all_mrr else 0.0,
        "nDCG@5": float(np.mean(all_ndcg5)) if all_ndcg5 else 0.0,
        "nDCG@10": float(np.mean(all_ndcg10)) if all_ndcg10 else 0.0,
    }

    print("\n" + "=" * 40)
    print("CROSS-ENCODER VALIDATION METRICS")
    print("=" * 40)
    for k, v in metrics.items():
        if k == "Impressions":
            print(f"{k}: {v}")
        else:
            print(f"{k}: {v:.4f}")
    print("=" * 40)


if __name__ == "__main__":
    evaluate_cross_encoder(max_impressions=500)
