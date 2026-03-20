"""
embed_news.py — Offline LLM embedding pipeline.

Pre-computes 384-dim semantic embeddings for every news article using
`all-MiniLM-L6-v2` (~80 MB model, well within the 8 GB VRAM budget).

Usage:
    python data/embed_news.py                # GPU (default)
    python data/embed_news.py --device cpu   # CPU fallback

Outputs (in artifacts/processed/):
    - news_embeddings.pt   : dict  { news_id (str) → Tensor(384,) }
    - news_id_list.json    : ordered list of news IDs (for index mapping)

Engineering notes:
    • Embeddings are computed once, cached to disk, and never regenerated
      at training or serving time.  This is the key to staying within the
      VRAM budget — we only need the small ranker model in GPU memory at
      runtime.
    • Batch size of 256 keeps peak GPU memory well under 2 GB even on
      consumer hardware.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


def load_news() -> pd.DataFrame:
    """Load the parsed news parquet."""
    path = cfg.processed_dir / "news_parsed.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python data/download_mind.py` first."
        )
    return pd.read_parquet(path)


def compute_embeddings(
    news_df: pd.DataFrame,
    device: str = "cuda",
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """
    Encode 'title + abstract' for every article with all-MiniLM-L6-v2.

    Returns a dict  { news_id → Tensor(384,) }.
    """
    # ── resolve device (auto-fallback to CPU) ──
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA not available — falling back to CPU.")
        device = "cpu"

    log.info("Loading embedding model: %s", cfg.embedding.model_name)
    model = SentenceTransformer(cfg.embedding.model_name, device=device)
    model.max_seq_length = cfg.embedding.max_seq_length

    # ── prepare texts ──
    news_ids = news_df["news_id"].tolist()
    texts = (news_df["title"].fillna("") + " " + news_df["abstract"].fillna("")).tolist()
    log.info("Encoding %d articles (batch_size=%d, device=%s) …", len(texts), batch_size, device)

    # ── batch encode ──
    all_embeddings: list[torch.Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch_texts = texts[start : start + batch_size]
        embs = model.encode(
            batch_texts,
            convert_to_tensor=True,
            show_progress_bar=False,
            device=device,
        )
        # Move to CPU immediately to free GPU memory for the next batch
        all_embeddings.append(embs.cpu())

    embeddings_tensor = torch.cat(all_embeddings, dim=0)  # (N, 384)

    # ── build dict ──
    emb_dict: dict[str, torch.Tensor] = {}
    for i, nid in enumerate(news_ids):
        emb_dict[nid] = embeddings_tensor[i]

    log.info("Computed %d embeddings, shape per article: %s",
             len(emb_dict), embeddings_tensor.shape[1:])
    return emb_dict


def main(device: str = "cuda") -> None:
    news_df = load_news()

    emb_dict = compute_embeddings(
        news_df,
        device=device,
        batch_size=cfg.embedding.batch_size,
    )

    # ── save ──
    out_emb = cfg.processed_dir / "news_embeddings.pt"
    torch.save(emb_dict, out_emb)
    log.info("Saved embeddings → %s  (%.1f MB)",
             out_emb, out_emb.stat().st_size / 1e6)

    out_ids = cfg.processed_dir / "news_id_list.json"
    out_ids.write_text(json.dumps(list(emb_dict.keys())))
    log.info("Saved news ID list → %s", out_ids)

    log.info("✅  Embedding pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute news embeddings")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    main(args.device)
