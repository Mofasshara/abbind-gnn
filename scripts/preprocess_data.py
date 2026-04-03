#!/usr/bin/env python3
"""Preprocess raw SKEMPI / SAbDab data and generate synthetic fallback.

Usage:
    python scripts/preprocess_data.py               # process real data
    python scripts/preprocess_data.py --synthetic   # generate synthetic only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from loguru import logger
from abbind_gnn.data.skempi import load_skempi, split_dataset
from abbind_gnn.data.sabdab import load_sabdab
from abbind_gnn.data.synthetic import generate_synthetic_dataset


RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SYNTHETIC_DIR = ROOT / "data" / "synthetic"


def process_skempi() -> None:
    csv_path = RAW_DIR / "skempi_v2.csv"
    if not csv_path.exists():
        logger.error(f"SKEMPI not found at {csv_path}. Run scripts/download_data.py first.")
        return

    df = load_skempi(csv_path)
    train, val, test = split_dataset(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "skempi_train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "skempi_val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "skempi_test.csv", index=False)
    logger.success(f"SKEMPI saved to {PROCESSED_DIR}/skempi_{{train,val,test}}.csv")


def process_sabdab() -> None:
    tsv_path = RAW_DIR / "sabdab_summary.tsv"
    if not tsv_path.exists():
        logger.error(f"SAbDab not found at {tsv_path}. Run scripts/download_data.py first.")
        return

    df = load_sabdab(tsv_path)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "sabdab_filtered.csv", index=False)
    logger.success(f"SAbDab saved to {PROCESSED_DIR}/sabdab_filtered.csv")


def generate_synthetic() -> None:
    _, df = generate_synthetic_dataset(n_complexes=500, seed=42, output_dir=SYNTHETIC_DIR)
    logger.success(f"Synthetic dataset: {len(df)} samples")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic data only")
    parser.add_argument("--all", action="store_true", help="Process real + synthetic")
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic()
    elif args.all:
        process_skempi()
        process_sabdab()
        generate_synthetic()
    else:
        process_skempi()
        process_sabdab()
        generate_synthetic()  # always generate synthetic as fallback


if __name__ == "__main__":
    main()
