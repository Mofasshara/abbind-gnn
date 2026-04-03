"""PyTorch Dataset wrappers for AbBind-GNN training.

Bridges the data layer (SKEMPI / SAbDab / synthetic) with PyTorch
Geometric DataLoader by wrapping each complex as a graph-based sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from loguru import logger


class BindingAffinityDataset(Dataset):
    """Dataset of antibody–antigen complexes for binding affinity prediction.

    Each item is a dict with keys:
        sequence: str
        binding_score: float (label, 0–1)
        ddg: float (raw ΔΔG kcal/mol)
        name: str

    Graphs are built on-the-fly in the collate function using the
    graph construction module (see abbind_gnn.graph.builder).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        sequence_col: str = "heavy_chain",
        label_col: str = "binding_score",
        ddg_col: str = "ddg",
        name_col: str = "pdb_id",
        transform: Optional[Callable] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.sequence_col = sequence_col
        self.label_col = label_col
        self.ddg_col = ddg_col
        self.name_col = name_col
        self.transform = transform

        logger.info(f"Dataset initialized: {len(self.df)} samples")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        item = {
            "sequence": str(row[self.sequence_col]),
            "binding_score": float(row[self.label_col]),
            "ddg": float(row.get(self.ddg_col, 0.0)),
            "name": str(row.get(self.name_col, f"sample_{idx}")),
        }

        # Optionally include CDR sequences
        for cdr in ["cdr_H1", "cdr_H2", "cdr_H3", "cdr_L1", "cdr_L2", "cdr_L3"]:
            if cdr in self.df.columns:
                item[cdr] = str(row[cdr])

        if self.transform:
            item = self.transform(item)

        return item

    @classmethod
    def from_csv(cls, path: str | Path, **kwargs) -> "BindingAffinityDataset":
        df = pd.read_csv(path)
        return cls(df, **kwargs)

    def stats(self) -> dict:
        scores = self.df[self.label_col]
        return {
            "n": len(self.df),
            "score_mean": float(scores.mean()),
            "score_std": float(scores.std()),
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
        }


def build_dataloaders(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple["BindingAffinityDataset", "BindingAffinityDataset", "BindingAffinityDataset"]:
    """Split dataframe and return train/val/test datasets."""
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))

    n_train = int(len(df) * train_frac)
    n_val = int(len(df) * val_frac)

    train_df = df.iloc[idx[:n_train]].reset_index(drop=True)
    val_df = df.iloc[idx[n_train: n_train + n_val]].reset_index(drop=True)
    test_df = df.iloc[idx[n_train + n_val:]].reset_index(drop=True)

    return (
        BindingAffinityDataset(train_df),
        BindingAffinityDataset(val_df),
        BindingAffinityDataset(test_df),
    )
