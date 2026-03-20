"""
enrich_news.py — LLM-powered offline feature enrichment using Flan-T5-small.

Uses Google's Flan-T5-small (~300MB) to extract structured features from
each news article *offline*.  These enriched features are saved to disk
and later consumed by the DCN V2 ranker and the explainability module.

Features extracted per article:
  1. **Topic tag**      — a single high-level topic label (e.g. "technology")
  2. **Sentiment**      — "positive", "negative", or "neutral"
  3. **Summary phrase**  — a short 1-sentence summary for explanations

Why Flan-T5-small?
  • 300 MB fits comfortably alongside MiniLM in 8 GB VRAM
  • Instruction-tuned → zero-shot prompting works out of the box
  • Fast enough for batch processing (~160K articles in ~30-60 min on GPU)

Usage:
    python data/enrich_news.py                 # GPU
    python data/enrich_news.py --device cpu     # CPU (slower)

Outputs (in artifacts/processed/):
    - news_enriched.parquet   : news_id, topic, sentiment, summary_phrase
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, T5Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# Prompt templates (Flan-T5 instruction format)
# ─────────────────────────────────────────────────────────────────────
TOPIC_PROMPT = (
    "Classify the topic of this news article in one or two words.\n\n"
    "Title: {title}\n"
    "Abstract: {abstract}\n\n"
    "Topic:"
)

SENTIMENT_PROMPT = (
    "What is the sentiment of this news headline? "
    "Answer with one word: positive, negative, or neutral.\n\n"
    "Headline: {title}\n\n"
    "Sentiment:"
)

SUMMARY_PROMPT = (
    "Summarize this news article in one short sentence.\n\n"
    "Title: {title}\n"
    "Abstract: {abstract}\n\n"
    "Summary:"
)


class FlanT5Enricher:
    """Batch feature extraction using Flan-T5-small."""

    def __init__(self, device: str = "cuda") -> None:
        model_name = cfg.llm.model_name

        if device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA not available — falling back to CPU.")
            device = "cpu"

        self.device = torch.device(device)
        log.info("Loading %s on %s …", model_name, device)

        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        log.info("Model loaded.  Parameters: %.1fM",
                 sum(p.numel() for p in self.model.parameters()) / 1e6)

    @torch.no_grad()
    def _generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 30,
    ) -> list[str]:
        """Run batch generation and return decoded outputs."""
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # deterministic (greedy)
            num_beams=1,
        )

        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return [d.strip() for d in decoded]

    def enrich_batch(
        self,
        titles: list[str],
        abstracts: list[str],
    ) -> list[dict[str, str]]:
        """
        Extract topic, sentiment, and summary for a batch of articles.

        Returns list of dicts with keys: topic, sentiment, summary_phrase.
        """
        # ── build prompts ──
        topic_prompts = [
            TOPIC_PROMPT.format(title=t, abstract=a)
            for t, a in zip(titles, abstracts)
        ]
        sentiment_prompts = [
            SENTIMENT_PROMPT.format(title=t)
            for t in titles
        ]
        summary_prompts = [
            SUMMARY_PROMPT.format(title=t, abstract=a)
            for t, a in zip(titles, abstracts)
        ]

        # ── generate (3 passes per batch — still faster than 3× single-item) ──
        topics = self._generate_batch(topic_prompts, max_new_tokens=10)
        sentiments = self._generate_batch(sentiment_prompts, max_new_tokens=5)
        summaries = self._generate_batch(summary_prompts, max_new_tokens=40)

        # ── normalize sentiment ──
        valid_sentiments = {"positive", "negative", "neutral"}
        sentiments = [
            s.lower() if s.lower() in valid_sentiments else "neutral"
            for s in sentiments
        ]

        return [
            {"topic": t, "sentiment": s, "summary_phrase": sm}
            for t, s, sm in zip(topics, sentiments, summaries)
        ]


def main(device: str = "cuda") -> None:
    proc = cfg.processed_dir
    news_df = pd.read_parquet(proc / "news_parsed.parquet")
    log.info("Enriching %d articles with Flan-T5 …", len(news_df))

    enricher = FlanT5Enricher(device=device)
    batch_size = cfg.llm.batch_size

    all_results: list[dict[str, str]] = []
    titles = news_df["title"].fillna("").tolist()
    abstracts = news_df["abstract"].fillna("").tolist()

    for start in tqdm(range(0, len(titles), batch_size), desc="LLM Enrichment"):
        end = min(start + batch_size, len(titles))
        batch_results = enricher.enrich_batch(
            titles[start:end],
            abstracts[start:end],
        )
        all_results.extend(batch_results)

        # Free GPU cache periodically
        if device == "cuda" and (start // batch_size) % 10 == 0:
            torch.cuda.empty_cache()

    # ── save enriched features ──
    enriched_df = pd.DataFrame(all_results)
    enriched_df["news_id"] = news_df["news_id"].values
    enriched_df = enriched_df[["news_id", "topic", "sentiment", "summary_phrase"]]
    out_path = proc / "news_enriched.parquet"
    enriched_df.to_parquet(out_path, index=False)
    log.info("✅  Saved enriched features → %s", out_path)

    # ── save topic vocabulary ──
    import json
    topics = sorted(enriched_df["topic"].unique())
    topic_vocab = {t: i + 1 for i, t in enumerate(topics)}  # 0 = unknown
    (proc / "topic_vocab.json").write_text(json.dumps(topic_vocab, indent=2))

    sentiment_vocab = {"neutral": 1, "positive": 2, "negative": 3}
    (proc / "sentiment_vocab.json").write_text(json.dumps(sentiment_vocab, indent=2))

    log.info("✅  Topic vocab: %d unique topics.", len(topic_vocab))
    log.info("✅  LLM enrichment pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM feature enrichment")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    main(args.device)
