"""
dataset.py — PyTorch IterableDataset for MIND with sophisticated negative sampling.

This module implements the 2026 best-practice of differentiating between:
  1. **Hard negatives** (impressed-but-not-clicked): items shown to the user
     in an impression but not clicked.  These are the most informative
     negatives because the system *did* show them and the user *chose* not
     to click.
  2. **Easy negatives** (unobserved / random): items sampled uniformly from
     the full news corpus.  These represent items the user never saw and
     help the model distinguish broadly between relevant and irrelevant
     content.

Why this matters:
  • Training only on impressed negatives biases the model toward items the
    retrieval system already surfaced — the model never learns to reject
    clearly-irrelevant items.
  • Training only on random negatives makes the ranking task too easy and
    doesn't teach the model to make fine-grained distinctions.
  • Combining both yields a ranker that is both well-calibrated *and*
    discriminative.

Usage:
    from data.dataset import MINDIterableDataset
    ds = MINDIterableDataset(split="train")
    loader = DataLoader(ds, batch_size=1024)
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg

log = logging.getLogger(__name__)


class MINDIterableDataset(IterableDataset):
    """
    Streams (user_history_emb, candidate_emb, sparse_feats, label) tuples.

    For every positive (clicked) impression item, we sample:
      • `hard_neg_per_pos` impressed-but-not-clicked items (hard negatives)
      • `easy_neg_per_pos` random corpus items (easy negatives)

    The user history embedding is the mean-pool of the user's last
    `max_history_len` clicked article embeddings.

    Sparse features returned per candidate:
      • category_idx    (int)
      • subcategory_idx  (int)
      • topic_idx        (int)   — from Flan-T5 enrichment
      • sentiment_idx    (int)   — from Flan-T5 enrichment
    """

    def __init__(
        self,
        split: str = "train",
        hard_neg_per_pos: int | None = None,
        easy_neg_per_pos: int | None = None,
        max_history_len: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        dcfg = cfg.dataset
        self.split = split
        self.hard_neg_per_pos = hard_neg_per_pos or dcfg.hard_neg_per_pos
        self.easy_neg_per_pos = easy_neg_per_pos or dcfg.easy_neg_per_pos
        self.max_history_len = max_history_len or dcfg.max_history_len
        self.seed = seed or dcfg.seed

        proc = cfg.processed_dir

        # ── load pre-computed embeddings ──
        emb_path = proc / "news_embeddings.pt"
        if not emb_path.exists():
            raise FileNotFoundError(
                f"{emb_path} not found. Run `python data/embed_news.py` first."
            )
        self.embeddings: dict[str, torch.Tensor] = torch.load(
            emb_path, map_location="cpu", weights_only=True,
        )
        self.all_news_ids = list(self.embeddings.keys())

        # ── load news metadata for sparse features ──
        news_df = pd.read_parquet(proc / "news_parsed.parquet")
        cat_vocab = json.loads((proc / "category_vocab.json").read_text())
        subcat_vocab = json.loads((proc / "subcategory_vocab.json").read_text())

        self.news_category: dict[str, int] = {}
        self.news_subcategory: dict[str, int] = {}
        for _, row in news_df.iterrows():
            nid = row["news_id"]
            self.news_category[nid] = cat_vocab.get(row["category"], 0)
            self.news_subcategory[nid] = subcat_vocab.get(row["subcategory"], 0)

        # ── load LLM-enriched features (optional — graceful fallback) ──
        self.news_topic: dict[str, int] = {}
        self.news_sentiment: dict[str, int] = {}
        enriched_path = proc / "news_enriched.parquet"
        if enriched_path.exists():
            topic_vocab_path = proc / "topic_vocab.json"
            sentiment_vocab_path = proc / "sentiment_vocab.json"
            topic_vocab = json.loads(topic_vocab_path.read_text()) if topic_vocab_path.exists() else {}
            sentiment_vocab = json.loads(sentiment_vocab_path.read_text()) if sentiment_vocab_path.exists() else {}
            enriched_df = pd.read_parquet(enriched_path)
            for _, row in enriched_df.iterrows():
                nid = row["news_id"]
                self.news_topic[nid] = topic_vocab.get(row.get("topic", ""), 0)
                self.news_sentiment[nid] = sentiment_vocab.get(row.get("sentiment", ""), 0)
            log.info("  Loaded LLM-enriched features for %d articles.", len(enriched_df))
        else:
            log.warning("  news_enriched.parquet not found — using zeros for topic/sentiment.")

        # ── load behaviors ──
        beh_file = f"behaviors_{split}.parquet"
        beh_path = proc / beh_file
        if not beh_path.exists():
            raise FileNotFoundError(
                f"{beh_path} not found. Run `python data/download_mind.py` first."
            )
        self.behaviors_df = pd.read_parquet(beh_path)

        # ── zero vector for unknown news IDs ──
        self._zero = torch.zeros(cfg.embedding.embedding_dim)

        log.info(
            "MINDIterableDataset(%s): %d impressions, %d news articles, "
            "neg_ratio=%d_hard+%d_easy",
            split, len(self.behaviors_df), len(self.all_news_ids),
            self.hard_neg_per_pos, self.easy_neg_per_pos,
        )

    # ─────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────
    def _get_embedding(self, news_id: str) -> torch.Tensor:
        return self.embeddings.get(news_id, self._zero)

    def _compute_user_embedding(self, history_ids: list[str]) -> torch.Tensor:
        """Mean-pool of the user's recent click embeddings."""
        if not history_ids:
            return self._zero.clone()
        embs = [self._get_embedding(nid) for nid in history_ids[-self.max_history_len :]]
        return torch.stack(embs).mean(dim=0)

    def _make_sample(
        self,
        user_emb: torch.Tensor,
        news_id: str,
        label: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Build a single training sample."""
        cand_emb = self._get_embedding(news_id)
        sparse = torch.tensor([
            self.news_category.get(news_id, 0),
            self.news_subcategory.get(news_id, 0),
            self.news_topic.get(news_id, 0),
            self.news_sentiment.get(news_id, 0),
        ], dtype=torch.long)
        return user_emb, cand_emb, sparse, label

    # ─────────────────────────────────────────────────────────────────
    # Iteration
    # ─────────────────────────────────────────────────────────────────
    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]]:
        rng = random.Random(self.seed)

        for _, row in self.behaviors_df.iterrows():
            # ── parse user history ──
            history_str: str = row["history"]
            history_ids = history_str.split() if history_str else []
            user_emb = self._compute_user_embedding(history_ids)

            # ── parse impressions → positives and hard negatives ──
            imp_str: str = row["impressions"]
            if not imp_str:
                continue

            positives: list[str] = []
            hard_negatives: list[str] = []

            for pair in imp_str.split():
                parts = pair.split("-")
                if len(parts) != 2:
                    continue
                nid, label_str = parts
                if label_str == "1":
                    positives.append(nid)
                else:
                    hard_negatives.append(nid)

            if not positives:
                continue

            # ── yield samples for each positive ──
            for pos_id in positives:
                # 1. Yield the positive sample
                yield self._make_sample(user_emb, pos_id, 1.0)

                # 2. Sample hard negatives (impressed-but-not-clicked)
                n_hard = min(self.hard_neg_per_pos, len(hard_negatives))
                if n_hard > 0:
                    sampled_hard = rng.sample(hard_negatives, n_hard)
                    for neg_id in sampled_hard:
                        yield self._make_sample(user_emb, neg_id, 0.0)

                # 3. Sample easy negatives (random from full corpus)
                #    We exclude the positive and any impression items
                #    to ensure these are truly "unobserved"
                impression_set = set(positives) | set(hard_negatives)
                easy_count = 0
                max_attempts = self.easy_neg_per_pos * 3
                attempts = 0
                while easy_count < self.easy_neg_per_pos and attempts < max_attempts:
                    rand_id = rng.choice(self.all_news_ids)
                    if rand_id not in impression_set and rand_id not in history_ids:
                        yield self._make_sample(user_emb, rand_id, 0.0)
                        easy_count += 1
                    attempts += 1


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom collate for DataLoader.

    Returns:
        user_embs      : (B, 384)
        candidate_embs : (B, 384)
        sparse_feats   : (B, 4)   — [category, subcategory, topic, sentiment]
        labels         : (B,)
    """
    user_embs, cand_embs, sparse_feats, labels = zip(*batch)
    return (
        torch.stack(user_embs),
        torch.stack(cand_embs),
        torch.stack(sparse_feats),
        torch.tensor(labels, dtype=torch.float32),
    )
