"""
train.py — Training loop for the DCN V2 ranker.

Usage:
    python ranking/train.py                  # full training (5 epochs)
    python ranking/train.py --epochs 1 --quick-test   # smoke test

Saves:
    checkpoints/dcn_v2_best.pt    — best model by validation AUC
    checkpoints/dcn_v2_latest.pt  — latest epoch checkpoint
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg
from data.dataset import MINDIterableDataset, collate_fn
from evaluation.metrics import (
    auc_score,
    build_relevance_from_mind_impression,
    mrr_at_k,
    ndcg_at_k,
)
from ranking.dcn_v2 import DCNv2Ranker

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


def build_model() -> DCNv2Ranker:
    """
    Instantiates the DCN-V2 model dynamically adjusting vocabulary sizes
    by reading processed data artifacts from disk.

    Returns:
        DCNv2Ranker: The built PyTorch DCN-V2 ranking model.
    """
    proc = cfg.processed_dir

    cat_vocab = json.loads((proc / "category_vocab.json").read_text())
    subcat_vocab = json.loads((proc / "subcategory_vocab.json").read_text())

    # LLM-enriched vocabs (graceful fallback if not yet generated)
    topic_vocab_path = proc / "topic_vocab.json"
    sentiment_vocab_path = proc / "sentiment_vocab.json"
    topic_vocab = (
        json.loads(topic_vocab_path.read_text()) if topic_vocab_path.exists() else {}
    )
    sentiment_vocab = (
        json.loads(sentiment_vocab_path.read_text())
        if sentiment_vocab_path.exists()
        else {}
    )

    rcfg = cfg.ranker
    model = DCNv2Ranker(
        user_emb_dim=rcfg.user_emb_dim,
        candidate_emb_dim=rcfg.candidate_emb_dim,
        category_vocab_size=len(cat_vocab) + 1,
        subcategory_vocab_size=len(subcat_vocab) + 1,
        category_emb_dim=rcfg.category_emb_dim,
        subcategory_emb_dim=rcfg.subcategory_emb_dim,
        topic_vocab_size=max(len(topic_vocab) + 1, rcfg.topic_vocab_size),
        sentiment_vocab_size=max(len(sentiment_vocab) + 1, rcfg.sentiment_vocab_size),
        topic_emb_dim=rcfg.topic_emb_dim,
        sentiment_emb_dim=rcfg.sentiment_emb_dim,
        num_cross_layers=rcfg.num_cross_layers,
        deep_layer_sizes=rcfg.deep_layer_sizes,
        dropout=rcfg.dropout,
    )
    param_count = sum(p.numel() for p in model.parameters())
    log.info(
        "DCN-V2 model: %d parameters (%.2f MB)", param_count, param_count * 4 / 1e6
    )
    return model


def train_one_epoch(
    model: DCNv2Ranker,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_steps: int | None = None,
) -> tuple[float, float]:
    """
    Trains the DCN-V2 model for one complete epoch over the provided train DataLoader.

    Args:
        model (DCNv2Ranker): The ranking model architecture.
        loader (DataLoader): Training data iterable.
        criterion (nn.Module): Cost loss function mapping model outputs to numeric loss.
        optimizer (torch.optim.Optimizer): Model parameters optimizer step controller.
        device (torch.device): Device controlling tensors memory allocation.
        max_steps (int | None, optional): Limits training to N batches for smoke tests.

    Returns:
        tuple[float, float]: A tuple (average_loss, ROC_AUC_score).
    """
    model.train()
    total_loss = 0.0
    all_labels: list[float] = []
    all_preds: list[float] = []
    step = 0

    for user_emb, cand_emb, sparse, labels in loader:
        user_emb = user_emb.to(device)
        cand_emb = cand_emb.to(device)
        sparse = sparse.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        scores = model(user_emb, cand_emb, sparse)
        loss = criterion(scores, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(scores.detach().cpu().tolist())

        step += 1
        if step % 500 == 0:
            log.info("  step %d  loss=%.4f", step, loss.item())
        if max_steps and step >= max_steps:
            break

    avg_loss = total_loss / max(len(all_labels), 1)
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        auc = 0.5  # degenerate case (all same label)
    return avg_loss, auc


@torch.no_grad()
def evaluate(
    model: DCNv2Ranker,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_steps: int | None = None,
) -> tuple[float, float]:
    """
    Evaluates the current DCN-V2 model state on the validation set.

    Args:
        model (DCNv2Ranker): The ranking model to test.
        loader (DataLoader): Validation dataset iterable.
        criterion (nn.Module): The evaluation loss criterion.
        device (torch.device): Validation inference hardware parameter.
        max_steps (int | None, optional): Limits inference loop to N batches.

    Returns:
        tuple[float, float]: A tuple (average_val_loss, ROC_AUC_validation_score).
    """
    model.eval()
    total_loss = 0.0
    all_labels: list[float] = []
    all_preds: list[float] = []
    step = 0

    for user_emb, cand_emb, sparse, labels in loader:
        user_emb = user_emb.to(device)
        cand_emb = cand_emb.to(device)
        sparse = sparse.to(device)
        labels = labels.to(device)

        scores = model(user_emb, cand_emb, sparse)
        loss = criterion(scores, labels)

        total_loss += loss.item() * len(labels)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(scores.cpu().tolist())

        step += 1
        if max_steps and step >= max_steps:
            break

    avg_loss = total_loss / max(len(all_labels), 1)
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        auc = 0.5
    return avg_loss, auc


def load_dev_impression_eval_data() -> dict:
    """
    Loads validation impression sequences and required features into memory arrays.

    Returns:
        dict: A dictionary of structured feature lookups required for evaluating MRR, NDCG.

    Raises:
        FileNotFoundError: If the relevant artifacts or processed lists are absent.
    """
    proc = cfg.processed_dir

    beh_path = proc / "behaviors_dev.parquet"
    if not beh_path.exists():
        raise FileNotFoundError(f"{beh_path} not found.")

    news_path = proc / "news_parsed.parquet"
    if not news_path.exists():
        raise FileNotFoundError(f"{news_path} not found.")

    emb_path = proc / "news_embeddings.pt"
    if not emb_path.exists():
        raise FileNotFoundError(f"{emb_path} not found.")

    behaviors = pd.read_parquet(beh_path)
    news_df = pd.read_parquet(news_path)
    embeddings: dict[str, torch.Tensor] = torch.load(
        emb_path,
        map_location="cpu",
        weights_only=True,
    )

    cat_vocab = json.loads((proc / "category_vocab.json").read_text())
    subcat_vocab = json.loads((proc / "subcategory_vocab.json").read_text())

    news_category: dict[str, int] = {}
    news_subcategory: dict[str, int] = {}
    for _, row in news_df.iterrows():
        nid = row["news_id"]
        news_category[nid] = cat_vocab.get(row["category"], 0)
        news_subcategory[nid] = subcat_vocab.get(row["subcategory"], 0)

    topic_vocab_path = proc / "topic_vocab.json"
    sentiment_vocab_path = proc / "sentiment_vocab.json"
    topic_vocab = (
        json.loads(topic_vocab_path.read_text()) if topic_vocab_path.exists() else {}
    )
    sentiment_vocab = (
        json.loads(sentiment_vocab_path.read_text())
        if sentiment_vocab_path.exists()
        else {}
    )

    news_topic: dict[str, int] = {}
    news_sentiment: dict[str, int] = {}
    enriched_path = proc / "news_enriched.parquet"
    if enriched_path.exists():
        enriched_df = pd.read_parquet(enriched_path)
        for _, row in enriched_df.iterrows():
            nid = row["news_id"]
            news_topic[nid] = topic_vocab.get(row.get("topic", ""), 0)
            news_sentiment[nid] = sentiment_vocab.get(row.get("sentiment", ""), 0)

    return {
        "behaviors": behaviors,
        "embeddings": embeddings,
        "news_category": news_category,
        "news_subcategory": news_subcategory,
        "news_topic": news_topic,
        "news_sentiment": news_sentiment,
    }


@torch.no_grad()
def evaluate_impression_metrics(
    model: DCNv2Ranker,
    eval_data: dict,
    device: torch.device,
    max_impressions: int | None = None,
) -> dict[str, float]:
    """
    Evaluates leaderboard-style metrics by running predicting sequences over developer impressions.

    Iteratively formulates batches corresponding to lists of candidates seen during individual
    developer impressions and feeds them through DCN. Re-ranks based on the probabilities to
    derive the ROC-AUC, Mean Reciprocal Rank (MRR), and NDCG metrics.

    Args:
        model (DCNv2Ranker): Model checkpoint to evaluate.
        eval_data (dict): Reference features cache structure built in `load_dev_impression_eval_data`.
        device (torch.device): Device controlling parameter location.
        max_impressions (int | None, optional): Terminate testing boundary count early.

    Returns:
        dict[str, float]: Detailed evaluation metrics overview.
    """
    model.eval()

    behaviors = eval_data["behaviors"]
    embeddings = eval_data["embeddings"]
    news_category = eval_data["news_category"]
    news_subcategory = eval_data["news_subcategory"]
    news_topic = eval_data["news_topic"]
    news_sentiment = eval_data["news_sentiment"]

    max_hist = cfg.dataset.max_history_len
    zero = torch.zeros(cfg.embedding.embedding_dim)

    auc_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg5_scores: list[float] = []
    ndcg10_scores: list[float] = []

    for idx, row in behaviors.iterrows():
        if max_impressions and idx >= max_impressions:
            break

        imp_str = row["impressions"]
        if not imp_str:
            continue

        impressed, rel_map = build_relevance_from_mind_impression(imp_str)
        if not impressed:
            continue

        history_str = row["history"]
        history_ids = history_str.split() if history_str else []

        hist_embs = [
            embeddings[nid] for nid in history_ids[-max_hist:] if nid in embeddings
        ]
        user_emb = torch.stack(hist_embs).mean(dim=0) if hist_embs else zero

        user_batch = user_emb.unsqueeze(0).expand(len(impressed), -1).to(device)
        cand_embs = torch.stack([embeddings.get(nid, zero) for nid in impressed]).to(
            device
        )

        sparse_feats = torch.tensor(
            [
                [
                    news_category.get(nid, 0),
                    news_subcategory.get(nid, 0),
                    news_topic.get(nid, 0),
                    news_sentiment.get(nid, 0),
                ]
                for nid in impressed
            ],
            dtype=torch.long,
        ).to(device)

        scores = model(user_batch, cand_embs, sparse_feats).cpu().tolist()
        labels = [rel_map.get(nid, 0.0) for nid in impressed]

        ranked_ids = [
            nid
            for nid, _ in sorted(
                zip(impressed, scores),
                key=lambda x: x[1],
                reverse=True,
            )
        ]

        auc_scores.append(auc_score(labels, scores))
        mrr_scores.append(mrr_at_k(ranked_ids, rel_map))
        ndcg5_scores.append(ndcg_at_k(ranked_ids, rel_map, k=5))
        ndcg10_scores.append(ndcg_at_k(ranked_ids, rel_map, k=10))

    if not auc_scores:
        return {
            "auc": 0.5,
            "mrr": 0.0,
            "ndcg@5": 0.0,
            "ndcg@10": 0.0,
            "num_impressions": 0.0,
        }

    return {
        "auc": float(np.mean(auc_scores)),
        "mrr": float(np.mean(mrr_scores)),
        "ndcg@5": float(np.mean(ndcg5_scores)),
        "ndcg@10": float(np.mean(ndcg10_scores)),
        "num_impressions": float(len(auc_scores)),
    }


def main(epochs: int = 5, quick_test: bool = False) -> None:
    """
    Main execution loop training the Stage-2 Deep Cross Network.

    Performs data caching lookups, DataLoader creation, parameter setups, then
    interleaves training and offline sequence dev testing. Outputs checkpoint metrics
    in checkpoints/ dir.

    Args:
        epochs (int, optional): Configured training length iterations. Defaults to 5.
        quick_test (bool, optional): Activates smoke testing by cutting iteration boundary early.
    """
    device = torch.device(cfg.ranker.device if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── model ──
    model = build_model().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.ranker.learning_rate,
        weight_decay=cfg.ranker.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6,
    )

    # ── data ──
    batch_size = cfg.ranker.batch_size
    max_steps = 50 if quick_test else None

    train_ds = MINDIterableDataset(split="train")
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    dev_ds = MINDIterableDataset(split="dev")
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    try:
        impression_eval_data = load_dev_impression_eval_data()
        log.info(
            "Loaded dev impression eval data: %d rows",
            len(impression_eval_data["behaviors"]),
        )
    except Exception as e:
        impression_eval_data = None
        log.warning("Could not load impression-level eval data: %s", e)

    # ── training loop ──
    best_auc = 0.0
    patience_counter = 0
    ckpt_dir = cfg.model_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_auc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_steps=max_steps,
        )
        val_loss, val_auc = evaluate(
            model,
            dev_loader,
            criterion,
            device,
            max_steps=max_steps,
        )
        if impression_eval_data is not None:
            impression_metrics = evaluate_impression_metrics(
                model,
                eval_data=impression_eval_data,
                device=device,
                max_impressions=200 if quick_test else None,
            )
        else:
            impression_metrics = {
                "auc": 0.5,
                "mrr": 0.0,
                "ndcg@5": 0.0,
                "ndcg@10": 0.0,
                "num_impressions": 0.0,
            }
        scheduler.step()

        elapsed = time.time() - t0
        log.info(
            "Epoch %d/%d  (%.0fs)  "
            "train_loss=%.4f  train_AUC=%.4f  "
            "val_loss=%.4f  val_AUC=%.4f  "
            "AUC=%.4f  MRR=%.4f  nDCG@5=%.4f  nDCG@10=%.4f  "
            "n_imps=%d  lr=%.2e",
            epoch,
            epochs,
            elapsed,
            train_loss,
            train_auc,
            val_loss,
            val_auc,
            impression_metrics["auc"],
            impression_metrics["mrr"],
            impression_metrics["ndcg@5"],
            impression_metrics["ndcg@10"],
            int(impression_metrics["num_impressions"]),
            optimizer.param_groups[0]["lr"],
        )

        # ── checkpointing ──
        torch.save(model.state_dict(), ckpt_dir / "dcn_v2_latest.pt")

        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_dir / "dcn_v2_best.pt")
            log.info("  ✓ New best val AUC: %.4f — saved.", best_auc)
        else:
            patience_counter += 1
            if patience_counter >= cfg.ranker.patience:
                log.info(
                    "  Early stopping after %d epochs without improvement.",
                    patience_counter,
                )
                break

    log.info("✅  Training complete.  Best val AUC: %.4f", best_auc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DCN-V2 ranker")
    parser.add_argument("--epochs", type=int, default=cfg.ranker.epochs)
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run only 50 steps per epoch (smoke test)",
    )
    args = parser.parse_args()
    main(epochs=args.epochs, quick_test=args.quick_test)
