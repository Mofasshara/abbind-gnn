#!/usr/bin/env python3
"""Download and verify real datasets: SKEMPI 2.0 and SAbDab summary."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests
from loguru import logger
from tqdm import tqdm

# Project root
ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw"

DATASETS = {
    "skempi_v2": {
        "url": "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv",
        "filename": "skempi_v2.csv",
        "description": "SKEMPI 2.0 — protein–protein binding ΔΔG dataset",
    },
    "sabdab_summary": {
        "url": "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/summary/all/",
        "filename": "sabdab_summary.tsv",
        "description": "SAbDab — structural antibody database summary",
    },
}


def download_file(url: str, dest: Path, description: str = "") -> bool:
    """Stream-download a file with progress bar. Returns True on success."""
    logger.info(f"Downloading {description or url}")
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        dest.parent.mkdir(parents=True, exist_ok=True)

        with open(dest, "wb") as f, tqdm(
            desc=dest.name,
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))

        logger.success(f"Saved → {dest}")
        return True

    except requests.RequestException as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def verify_file(path: Path, min_bytes: int = 1000) -> bool:
    """Basic sanity check — file exists and is not empty."""
    if not path.exists():
        logger.warning(f"Missing: {path}")
        return False
    size = path.stat().st_size
    if size < min_bytes:
        logger.warning(f"File too small ({size} bytes): {path}")
        return False
    logger.info(f"Verified {path.name} ({size / 1024:.1f} KB)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AbBind-GNN datasets")
    parser.add_argument("--dataset", choices=list(DATASETS) + ["all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    targets = DATASETS if args.dataset == "all" else {args.dataset: DATASETS[args.dataset]}
    failed = []

    for key, info in targets.items():
        dest = args.output_dir / info["filename"]
        if dest.exists() and not args.force:
            logger.info(f"Already exists (skip): {dest}. Use --force to re-download.")
            continue
        ok = download_file(info["url"], dest, info["description"])
        if not ok:
            failed.append(key)

    # Verify
    logger.info("Verifying downloads...")
    for key, info in targets.items():
        dest = args.output_dir / info["filename"]
        verify_file(dest)

    if failed:
        logger.error(f"Failed datasets: {failed}")
        sys.exit(1)

    logger.success("All downloads complete. Run: python scripts/preprocess_data.py")


if __name__ == "__main__":
    main()
