"""SKEMPI 2.0 dataset loader and preprocessor.

SKEMPI 2.0 provides ΔΔG measurements for point mutations at protein–protein
interfaces, making it the primary training signal for binding affinity prediction.

Schema (selected columns):
    #Pdb           — PDB ID + chains, e.g. 1CSE_E_I
    Mutation(s)_cleaned — comma-sep mutations, e.g. EI38A
    ddG            — experimental ΔΔG (kcal/mol), positive = destabilising
    Temperature    — assay temperature (°C)
    pH             — assay pH
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from abbind_gnn.exceptions import DataError


# Amino acid single-letter codes
AA_CODES = set("ACDEFGHIKLMNPQRSTVWY")


def load_skempi(path: str | Path) -> pd.DataFrame:
    """Load and clean SKEMPI 2.0 CSV.

    Args:
        path: Path to skempi_v2.csv

    Returns:
        DataFrame with standardised columns:
            pdb_id, chain_ab, chain_ag, mutations, ddg,
            sequence_wt (if resolvable), temperature, ph
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"SKEMPI file not found: {path}. Run scripts/download_data.py first.")

    logger.info(f"Loading SKEMPI 2.0 from {path}")
    df = pd.read_csv(path, sep=";", low_memory=False)

    # Normalise column names
    df.columns = [c.strip().lower().replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]

    required = {"#pdb", "mutations_cleaned", "ddg"}
    col_map = {"#pdb": "pdb_raw", "mutations_cleaned": "mutations"}
    available = set(df.columns)

    # Flexible column resolution (SKEMPI header changes across versions)
    if "mutation_s_cleaned" in available:
        df = df.rename(columns={"mutation_s_cleaned": "mutations"})
    elif "mutations_cleaned" in available:
        df = df.rename(columns={"mutations_cleaned": "mutations"})

    if "#pdb" in df.columns:
        df = df.rename(columns={"#pdb": "pdb_raw"})

    # Parse PDB ID + chains from e.g. "1CSE_E_I"
    df[["pdb_id", "chain_1", "chain_2"]] = (
        df["pdb_raw"]
        .str.strip()
        .str.upper()
        .str.extract(r"^([A-Z0-9]{4})_([A-Z])_([A-Z])$", expand=True)
    )

    # Drop rows with unparseable PDB IDs
    n_before = len(df)
    df = df.dropna(subset=["pdb_id", "ddg"])
    logger.info(f"Dropped {n_before - len(df)} rows with missing pdb_id or ddg")

    # Coerce ddg to float
    df["ddg"] = pd.to_numeric(df["ddg"], errors="coerce")
    df = df.dropna(subset=["ddg"])

    # Normalise ddg to binding score 0–1 via sigmoid-like transform
    # Higher score = better binding (lower ΔΔG = stabilising = better)
    ddg_vals = df["ddg"].values
    df["binding_score"] = _ddg_to_score(ddg_vals)

    # Retain useful columns
    keep = ["pdb_id", "chain_1", "chain_2", "mutations", "ddg", "binding_score"]
    for opt in ["temperature", "ph", "affinity_mut_parsed", "method"]:
        if opt in df.columns:
            keep.append(opt)

    df = df[[c for c in keep if c in df.columns]].reset_index(drop=True)
    logger.success(f"SKEMPI loaded: {len(df)} mutation records from {df['pdb_id'].nunique()} complexes")
    return df


def _ddg_to_score(ddg: np.ndarray) -> np.ndarray:
    """Convert ΔΔG (kcal/mol) to a normalised binding score [0, 1].

    Convention: negative ΔΔG → stabilising mutation → higher score.
    Uses a soft sigmoid centred at 0 with scale 2 kcal/mol.
    """
    return 1.0 / (1.0 + np.exp(ddg / 2.0))


def split_dataset(
    df: pd.DataFrame,
    train: float = 0.8,
    val: float = 0.1,
    test: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split by PDB ID (no data leakage across complexes)."""
    assert abs(train + val + test - 1.0) < 1e-6, "Splits must sum to 1"

    rng = np.random.default_rng(seed)
    pdb_ids = df["pdb_id"].unique()
    rng.shuffle(pdb_ids)

    n = len(pdb_ids)
    n_train = int(n * train)
    n_val = int(n * val)

    train_ids = set(pdb_ids[:n_train])
    val_ids = set(pdb_ids[n_train: n_train + n_val])
    test_ids = set(pdb_ids[n_train + n_val:])

    df_train = df[df["pdb_id"].isin(train_ids)].reset_index(drop=True)
    df_val = df[df["pdb_id"].isin(val_ids)].reset_index(drop=True)
    df_test = df[df["pdb_id"].isin(test_ids)].reset_index(drop=True)

    logger.info(
        f"Split → train: {len(df_train)}, val: {len(df_val)}, test: {len(df_test)}"
    )
    return df_train, df_val, df_test
