"""Tests for data layer: synthetic generation, SKEMPI loader, CDR masks."""

import numpy as np
import pandas as pd
import pytest

from abbind_gnn.data.synthetic import (
    generate_antibody, generate_antigen, generate_synthetic_dataset,
    ALL_AA,
)
from abbind_gnn.data.skempi import _ddg_to_score, split_dataset
from abbind_gnn.data.dataset import BindingAffinityDataset
from abbind_gnn.graph.cdr_utils import build_cdr_mask, build_full_cdr_mask


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data
# ─────────────────────────────────────────────────────────────────────────────

def test_generate_antibody_structure():
    ab = generate_antibody("test_ab", rng=np.random.default_rng(0))
    assert ab.name == "test_ab"
    assert len(ab.sequence) > 50
    assert ab.heavy_chain is not None
    assert ab.light_chain is not None
    assert "H3" in ab.cdr_regions
    assert "L3" in ab.cdr_regions
    # CDR-H3 should appear in heavy chain
    assert ab.cdr_regions["H3"] in ab.heavy_chain


def test_generate_antibody_cdr_lengths():
    rng = np.random.default_rng(42)
    for _ in range(10):
        ab = generate_antibody(rng=rng)
        # CDR-H3 should be within realistic length range (5–17 aa)
        assert 5 <= len(ab.cdr_regions.get("H3", "")) <= 20


def test_generate_antigen():
    ag = generate_antigen("test_ag", length=100, rng=np.random.default_rng(0))
    assert ag.name == "test_ag"
    assert len(ag.sequence) == 100
    assert all(aa in ALL_AA for aa in ag.sequence)


def test_generate_synthetic_dataset():
    complexes, df = generate_synthetic_dataset(n_complexes=50, seed=0)
    assert len(complexes) == 50
    assert len(df) == 50
    assert "binding_score" in df.columns
    assert "ddg" in df.columns
    assert df["binding_score"].between(0, 1).all()


def test_synthetic_binding_score_distribution():
    """Binding scores should be roughly centred (not degenerate)."""
    _, df = generate_synthetic_dataset(n_complexes=200, seed=1)
    mean = df["binding_score"].mean()
    std = df["binding_score"].std()
    assert 0.3 < mean < 0.8, f"Mean score {mean:.3f} out of expected range"
    assert std > 0.05, f"Score std {std:.3f} too small — degenerate distribution"


# ─────────────────────────────────────────────────────────────────────────────
# SKEMPI transforms
# ─────────────────────────────────────────────────────────────────────────────

def test_ddg_to_score_direction():
    """Negative ΔΔG (stabilising) should map to high score."""
    scores = _ddg_to_score(np.array([-3.0, -1.0, 0.0, 1.0, 3.0]))
    assert scores[0] > scores[-1], "Negative ΔΔG should give higher score"
    assert (scores >= 0).all() and (scores <= 1).all()


def test_split_dataset():
    df = pd.DataFrame({
        "pdb_id": [f"PDB{i:04d}" for i in range(100)],
        "ddg": np.random.randn(100),
        "binding_score": np.random.rand(100),
    })
    train, val, test = split_dataset(df, train=0.8, val=0.1, test=0.1, seed=0)
    assert len(train) + len(val) + len(test) == 100
    # No PDB ID should appear in multiple splits
    assert len(set(train["pdb_id"]) & set(val["pdb_id"])) == 0
    assert len(set(train["pdb_id"]) & set(test["pdb_id"])) == 0


# ─────────────────────────────────────────────────────────────────────────────
# CDR utilities
# ─────────────────────────────────────────────────────────────────────────────

def test_build_cdr_mask_with_cdr_dict():
    heavy = "EVQLVESGGGLVQPGGSLRLSCAASABCDEFWVRQAPGKGLEWVSGHTFSSYAWVRQAPGKGLEWVSRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARDNYGYYYYWGQGTLVTVSS"
    cdr_dict = {"H1": "ABCDEF", "H2": "GHTFSSYA"}
    mask = build_cdr_mask(heavy, chain="H", cdr_dict=cdr_dict)
    assert mask.dtype == bool
    assert mask.shape[0] == len(heavy)
    # CDR residues should be marked
    assert mask.sum() > 0


def test_build_cdr_mask_heuristic():
    """Heuristic should mark some residues as CDR even without explicit sequences."""
    heavy = "A" * 120
    mask = build_cdr_mask(heavy, chain="H")
    assert mask.shape[0] == 120
    assert mask.sum() > 0


def test_build_full_cdr_mask_length():
    heavy = "A" * 120
    light = "B" * 110
    mask = build_full_cdr_mask(heavy, light)
    expected_len = 120 + 5 + 110  # heavy + G4S + light
    assert mask.shape[0] == expected_len


# ─────────────────────────────────────────────────────────────────────────────
# Dataset wrapper
# ─────────────────────────────────────────────────────────────────────────────

def test_binding_affinity_dataset():
    df = pd.DataFrame({
        "heavy_chain": ["EVQLVES"] * 10,
        "binding_score": np.random.rand(10),
        "ddg": np.random.randn(10),
        "pdb_id": [f"PDB{i}" for i in range(10)],
    })
    ds = BindingAffinityDataset(df)
    assert len(ds) == 10
    item = ds[0]
    assert "sequence" in item
    assert "binding_score" in item
    assert 0.0 <= item["binding_score"] <= 1.0


def test_dataset_stats():
    _, df = generate_synthetic_dataset(n_complexes=100, seed=0)
    ds = BindingAffinityDataset(df)
    stats = ds.stats()
    assert "n" in stats
    assert stats["n"] == 100
    assert stats["score_min"] >= 0
    assert stats["score_max"] <= 1
