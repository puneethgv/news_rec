"""
Centralized configuration for the LLM-Enhanced Two-Stage Content Recommender.

All paths, model names, hyperparameters, and infrastructure settings are
defined here as frozen dataclasses. Import `cfg` from this module everywhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────
# Path Configuration
# ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "artifacts"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "checkpoints"

for _d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class EmbeddingConfig:
    """Settings for the offline embedding pipeline."""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    batch_size: int = 256          # encode batch size – safe for 8 GB VRAM
    max_seq_length: int = 128      # title + abstract rarely exceeds this
    device: str = "cuda"           # will auto-fallback to cpu in code


@dataclass(frozen=True)
class DatasetConfig:
    """Settings for the training IterableDataset."""
    mind_size: str = "small"                    # "small" | "large"
    max_history_len: int = 50                   # user history truncation
    hard_neg_per_pos: int = 2                   # impressed-but-not-clicked
    easy_neg_per_pos: int = 2                   # random unobserved
    seed: int = 42


@dataclass(frozen=True)
class QdrantConfig:
    """Connection & collection settings for Qdrant."""
    host: str = os.getenv("QDRANT_HOST", "localhost")
    port: int = int(os.getenv("QDRANT_PORT", "6333"))
    collection_name: str = "mind_news"
    embedding_dim: int = 384
    upsert_batch_size: int = 256


@dataclass(frozen=True)
class RetrievalConfig:
    """Hybrid retrieval knobs."""
    top_k: int = 100                            # candidates to retrieve
    cold_start_history_threshold: int = 3       # min clicks for semantic search
    popularity_fallback_limit: int = 100        # cold-start fallback count


@dataclass(frozen=True)
class LLMConfig:
    """Settings for the Flan-T5 offline enrichment pipeline."""
    model_name: str = "google/flan-t5-small"    # ~300 MB, fits in 8 GB VRAM
    batch_size: int = 32                         # generation batch size
    max_new_tokens: int = 40


@dataclass(frozen=True)
class RankerConfig:
    """DCN V2 architecture & training hyperparameters."""
    # --- input dimensions ---
    user_emb_dim: int = 384
    candidate_emb_dim: int = 384
    category_vocab_size: int = 300              # will be overridden from data
    subcategory_vocab_size: int = 600           # will be overridden from data
    category_emb_dim: int = 16
    subcategory_emb_dim: int = 16

    # --- LLM-enriched feature dimensions ---
    topic_vocab_size: int = 500                 # overridden from data
    sentiment_vocab_size: int = 4               # neutral/positive/negative + pad
    topic_emb_dim: int = 16
    sentiment_emb_dim: int = 8

    # --- cross network ---
    num_cross_layers: int = 4                    # was 3 — deeper feature crosses

    # --- deep network ---
    deep_layer_sizes: tuple[int, ...] = (1024, 512, 256, 128)  # deeper MLP
    dropout: float = 0.15

    # --- training ---
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 10
    batch_size: int = 1024
    patience: int = 3                            # early stopping patience
    device: str = "cuda"


@dataclass(frozen=True)
class ServingConfig:
    """FastAPI runtime settings."""
    host: str = "0.0.0.0"
    port: int = 8000
    top_n: int = 10                              # final recommendations


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container."""
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    # === paths (derived) ===
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    raw_dir: Path = RAW_DIR
    processed_dir: Path = PROCESSED_DIR
    model_dir: Path = MODEL_DIR


# Singleton config – import this everywhere
cfg = AppConfig()
