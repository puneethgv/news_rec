import logging
from typing import Sequence

import torch
from sentence_transformers import CrossEncoder

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg

log = logging.getLogger(__name__)


class CrossEncoderRanker:
    """
    Stage 3 Re-ranker.
    Applies token-level cross-attention to (Query, Document) pairs.
    """

    def __init__(self):
        """
        Initializes the CrossEncoder ranker, loading the weights into memory.
        Uses CUDA device if hardware supports it, else CPU fallback.
        """
        self.config = cfg.cross_encoder
        self.device = (
            "cuda"
            if torch.cuda.is_available() and self.config.device == "cuda"
            else "cpu"
        )
        log.info(
            f"Loading Cross-Encoder '{self.config.model_name}' on {self.device}..."
        )

        self.model = CrossEncoder(
            self.config.model_name, device=self.device, max_length=512
        )
        self.model.model.eval()

    @torch.no_grad()
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """
        Scores a list of documents against a query text.

        The model expects query-document pairs. Underlying scores range roughly from
        0-5 (Semantic Textual Similarity) and are aggressively normalized into [0, 1]
        using a square root curve for interface readability.

        Args:
            query (str): The search query, often formulated from recently read titles.
            documents (Sequence[str]): A sequence of candidate text titles to evaluate.

        Returns:
            list[float]: A list of relevance scores (higher = more relevant) bounded in [0, 1].
        """
        if not documents:
            return []

        # CrossEncoder expects a list of [query, doc] pairs
        pairs = [[query, doc] for doc in documents]

        # STS model outputs scores on a 0–5 scale (5 = identical meaning).
        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        scores_t = torch.tensor(raw_scores, dtype=torch.float32)

        log.info(
            "Cross-Encoder STS scores — min: %.3f, max: %.3f, mean: %.3f",
            scores_t.min().item(),
            scores_t.max().item(),
            scores_t.mean().item(),
        )

        # Normalize from 0–5 → 0–1.
        # Even topically related titles won't be "identical" sentences, so STS
        # scores max out around 0.5 - 1.0 (normalized 0.1 - 0.2).
        # We apply a square root to pull the scores up for better UI readability
        # while perfectly preserving the ranking order.
        probs = (scores_t / 5.0).clamp(0.0, 1.0).sqrt().tolist()
        return probs
