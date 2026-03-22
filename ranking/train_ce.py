import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sentence_transformers import CrossEncoder, InputExample
from sentence_transformers.cross_encoder.evaluation import (
    CEBinaryClassificationEvaluator,
)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)


class CETitleDataset(Dataset):
    """
    Map-style Dataset for CrossEncoder training.
    Loads all positive/negative pairs from MIND click logs into memory.
    """

    def __init__(self, split: str = "train", max_impressions: int = None):
        """
        Initializes the Map-style Dataset for CrossEncoder training.

        Loads all positive and negative pairs from MIND click logs into memory.
        Reads user interaction paths from formatted parquet datasets.

        Args:
            split (str, optional): Target dataset split ("train" or "dev"). Defaults to "train".
            max_impressions (int, optional): Cutoff limit for pairs loaded. Defaults to None.
        """
        self.examples = []
        proc = cfg.processed_dir

        beh_path = proc / f"behaviors_{split}.parquet"
        news_path = proc / "news_parsed.parquet"

        if not beh_path.exists() or not news_path.exists():
            raise FileNotFoundError("Run data processing scripts first.")

        behaviors = pd.read_parquet(beh_path)
        news_df = pd.read_parquet(news_path)
        title_map = dict(zip(news_df["news_id"], news_df["title"]))

        count = 0
        log.info(f"Building CE dataset from {split} split...")
        # Use itertuples for massive speedup over iterrows
        for row in behaviors.itertuples():
            if max_impressions and count >= max_impressions:
                break

            history_ids = row.history if row.history is not None else []
            imp_str = row.impressions
            if not imp_str:
                continue

            # Extract last 3 history titles to form the query
            recent_hist = (
                history_ids[-3:]
                if isinstance(history_ids, (list, np.ndarray))
                else (history_ids.split()[-3:] if isinstance(history_ids, str) else [])
            )
            hist_titles = [title_map.get(nid, "") for nid in recent_hist]
            query = " ".join(t for t in hist_titles if t)

            for pair in imp_str.split():
                parts = pair.split("-")
                if len(parts) != 2:
                    continue
                nid, label_str = parts

                label = 1.0 if label_str == "1" else 0.0
                cand_title = title_map.get(nid, "")

                # Filter empty texts
                if not query.strip() or not cand_title.strip():
                    continue

                self.examples.append(
                    InputExample(texts=[query, cand_title], label=label)
                )

            count += 1
            if count % 10000 == 0:
                log.info(
                    f"Processed {count} impressions, gathered {len(self.examples)} pairs..."
                )

        log.info(f"Total CE {split} pairs: {len(self.examples)}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def main(epochs: int = 10, max_impressions: int = None):
    """
    Main execution pipeline for retraining the STS Cross-Encoder model.

    Initializes the STS evaluator architecture, formats the training
    Pairs from the MIND click schema, and fits the HuggingFace model
    on the binary relevance classes.

    Args:
        epochs (int, optional): Epoch count limitation for retraining. Defaults to 10.
        max_impressions (int, optional): Number of impressions loaded per split.
                                         Defaults to utilizing the full dataset subset.
    """
    log.info(f"Starting Cross-Encoder Training for {epochs} epochs...")
    if max_impressions:
        log.info(f"Limiting to {max_impressions} training impressions.")

    # Use config model name
    model_name = cfg.cross_encoder.model_name

    ckpt_dir = cfg.model_dir / "sts_ce_best"
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Pretrained Model
    device = (
        "cuda"
        if torch.cuda.is_available() and cfg.cross_encoder.device == "cuda"
        else "cpu"
    )
    log.info(f"Loading '{model_name}' on {device}")
    model = CrossEncoder(model_name, num_labels=1, device=device)

    # 2. Build datasets
    train_dataset = CETitleDataset(split="train", max_impressions=max_impressions)

    # Create evaluation dataset / evaluator (use a small subset so eval is fast)
    dev_dataset = CETitleDataset(split="dev", max_impressions=2000)
    dev_pairs = [[ex.texts[0], ex.texts[1]] for ex in dev_dataset.examples]
    dev_labels = [ex.label for ex in dev_dataset.examples]
    dev_evaluator = CEBinaryClassificationEvaluator(
        dev_pairs, dev_labels, name="MIND-dev"
    )

    # 3. DataLoader
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=16)

    # 4. Train
    # We use 10% of train data for warmup
    warmup_steps = int(len(train_dataloader) * epochs * 0.1)

    model.fit(
        train_dataloader=train_dataloader,
        evaluator=dev_evaluator,
        epochs=epochs,
        evaluation_steps=5000,
        warmup_steps=warmup_steps,
        output_path=str(ckpt_dir),
        save_best_model=True,
        show_progress_bar=True,
    )

    log.info(f"Training complete. Best model saved to {ckpt_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain the Cross-Encoder")
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument(
        "--impressions",
        type=int,
        default=None,
        help="Limit number of training impressions",
    )
    args = parser.parse_args()
    main(epochs=args.epochs, max_impressions=args.impressions)
