"""
download_mind.py — Parse the locally downloaded Microsoft News Dataset (MIND).

Expects the MIND ZIP files to already be present in the project root:
    - MINDsmall_train.zip
    - MINDsmall_dev.zip

Usage:
    python data/download_mind.py              # parses MIND-small (default)

Outputs (in artifacts/processed/):
    - news_parsed.parquet         : cleaned news metadata
    - behaviors_train.parquet     : parsed training click behaviors
    - behaviors_dev.parquet       : parsed dev click behaviors
    - category_vocab.json         : {category: idx} mapping
    - subcategory_vocab.json      : {subcategory: idx} mapping
    - popularity.json             : {news_id: click_count} for cold-start
"""

from __future__ import annotations

import argparse
import json
import logging
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

# ── project imports ──
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Extract helpers
# ─────────────────────────────────────────────────────────────────────
def find_and_extract(zip_name: str) -> Path:
    """
    Locate a MIND ZIP file in the project root or raw dir, and extract it.
    Returns the extraction directory.
    """
    # Search in multiple locations
    search_dirs = [cfg.project_root, cfg.raw_dir, cfg.data_dir]
    zip_path: Path | None = None
    for d in search_dirs:
        candidate = d / zip_name
        if candidate.exists():
            zip_path = candidate
            break

    if zip_path is None:
        raise FileNotFoundError(
            f"{zip_name} not found in any of: {[str(d) for d in search_dirs]}\n"
            f"Please download MIND-small from https://msnews.github.io/ and\n"
            f"place the ZIP files in: {cfg.project_root}"
        )

    extract_dir = cfg.raw_dir / zip_name.replace(".zip", "")
    if extract_dir.exists():
        log.info("Already extracted: %s", extract_dir)
        return extract_dir

    log.info("Extracting %s → %s …", zip_path, extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(extract_dir))

    return extract_dir


# ─────────────────────────────────────────────────────────────────────
# Parsing MIND TSV files
# ─────────────────────────────────────────────────────────────────────
NEWS_COLUMNS = [
    "news_id", "category", "subcategory", "title",
    "abstract", "url", "title_entities", "abstract_entities",
]

BEHAVIOR_COLUMNS = [
    "impression_id", "user_id", "timestamp", "history", "impressions",
]


def parse_news(news_tsv: Path) -> pd.DataFrame:
    """Parse news.tsv → DataFrame with aligned columns."""
    df = pd.read_csv(
        news_tsv, sep="\t", header=None, names=NEWS_COLUMNS,
        usecols=[0, 1, 2, 3, 4],  # we only need the first 5 columns
        dtype=str,
    )
    df["abstract"] = df["abstract"].fillna("")
    df["title"] = df["title"].fillna("")
    df.drop_duplicates(subset="news_id", inplace=True)
    log.info("  Parsed %d unique news articles.", len(df))
    return df


def parse_behaviors(behaviors_tsv: Path) -> pd.DataFrame:
    """
    Parse behaviors.tsv → DataFrame.
    Each row = one impression.  The 'impressions' column is a space-separated
    list of `newsId-label` pairs (e.g. "N12345-1 N67890-0").
    """
    df = pd.read_csv(
        behaviors_tsv, sep="\t", header=None, names=BEHAVIOR_COLUMNS, dtype=str,
    )
    df["history"] = df["history"].fillna("")
    df["impressions"] = df["impressions"].fillna("")
    log.info("  Parsed %d behavior rows (impressions).", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────
# Vocabulary & popularity extraction
# ─────────────────────────────────────────────────────────────────────
def build_vocabs(news_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    """Build category → index and subcategory → index lookups."""
    cats = sorted(news_df["category"].dropna().unique())
    subcats = sorted(news_df["subcategory"].dropna().unique())
    cat_vocab = {c: i + 1 for i, c in enumerate(cats)}        # 0 = unknown
    subcat_vocab = {s: i + 1 for i, s in enumerate(subcats)}
    log.info("  Categories: %d, Sub-categories: %d", len(cat_vocab), len(subcat_vocab))
    return cat_vocab, subcat_vocab


def build_popularity(behaviors_df: pd.DataFrame) -> dict[str, int]:
    """
    Count total clicks per news_id across all impressions.
    Used for cold-start popularity fallback.
    """
    click_counter: Counter[str] = Counter()
    for imps in behaviors_df["impressions"]:
        if not imps:
            continue
        for pair in imps.split():
            parts = pair.split("-")
            if len(parts) == 2 and parts[1] == "1":
                click_counter[parts[0]] += 1
    log.info("  Popularity map covers %d news items.", len(click_counter))
    return dict(click_counter)


# ─────────────────────────────────────────────────────────────────────
# Main orchestrator
# ─────────────────────────────────────────────────────────────────────
def main(mind_size: str = "small") -> None:
    out = cfg.processed_dir

    # ── extract ZIPs ──
    train_dir = find_and_extract(f"MIND{mind_size}_train.zip")
    dev_dir   = find_and_extract(f"MIND{mind_size}_dev.zip")

    # ── locate TSV files (may be in subdirectories) ──
    def find_tsv(root: Path, name: str) -> Path:
        candidates = list(root.rglob(name))
        if not candidates:
            raise FileNotFoundError(f"{name} not found under {root}")
        return candidates[0]

    # ── parse news (merge train + dev; they overlap heavily) ──
    log.info("Parsing news …")
    news_train = parse_news(find_tsv(train_dir, "news.tsv"))
    news_dev   = parse_news(find_tsv(dev_dir,   "news.tsv"))
    news_all   = pd.concat([news_train, news_dev]).drop_duplicates(subset="news_id")
    news_all.to_parquet(out / "news_parsed.parquet", index=False)
    log.info("Saved %d news articles → %s", len(news_all), out / "news_parsed.parquet")

    # ── parse behaviors ──
    log.info("Parsing train behaviors …")
    beh_train = parse_behaviors(find_tsv(train_dir, "behaviors.tsv"))
    beh_train.to_parquet(out / "behaviors_train.parquet", index=False)

    log.info("Parsing dev behaviors …")
    beh_dev = parse_behaviors(find_tsv(dev_dir, "behaviors.tsv"))
    beh_dev.to_parquet(out / "behaviors_dev.parquet", index=False)

    # ── vocabularies ──
    cat_vocab, subcat_vocab = build_vocabs(news_all)
    (out / "category_vocab.json").write_text(json.dumps(cat_vocab, indent=2))
    (out / "subcategory_vocab.json").write_text(json.dumps(subcat_vocab, indent=2))

    # ── popularity ──
    popularity = build_popularity(beh_train)
    (out / "popularity.json").write_text(json.dumps(popularity))

    log.info("✅  MIND-%s data pipeline complete.", mind_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse MIND dataset from local ZIPs")
    parser.add_argument("--size", choices=["small", "large"], default="small")
    args = parser.parse_args()
    main(args.size)
