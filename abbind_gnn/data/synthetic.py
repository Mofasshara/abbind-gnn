"""Synthetic data generator for pipeline testing and demos.

Generates realistic-looking antibody + antigen sequences with
plausible CDR regions and synthetic ΔΔG values, so the full
pipeline can run end-to-end without downloading real datasets.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from abbind_gnn.types import AntibodySequence, AntigenSequence, BindingComplex


# Amino acids by physicochemical class for realistic mutations
AA_HYDROPHOBIC = list("AVILMFYW")
AA_POLAR = list("STNQ")
AA_CHARGED = list("DEKRH")
AA_SPECIAL = list("CGP")
ALL_AA = AA_HYDROPHOBIC + AA_POLAR + AA_CHARGED + AA_SPECIAL

# Canonical CDR-H3 length distribution (Chothia, antibody structures)
CDR_H3_LENGTH_DIST = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
CDR_H3_WEIGHTS = [2, 5, 10, 18, 20, 18, 12, 7, 4, 2, 1, 0.5, 0.5]

# Framework region templates (simplified VH framework)
VH_FR1 = "EVQLVESGGGLVQPGGSLRLSCAAS"
VH_FR2 = "WVRQAPGKGLEWVS"
VH_FR3 = "RFTISRDNSKNTLYLQMNSLRAEDTAVYYCAR"
VH_FR4 = "WGQGTLVTVSS"

VL_FR1 = "DIQMTQSPSSLSASVGDRVTITC"
VL_FR2 = "WYQQKPGKAPKLLIY"
VL_FR3 = "GVPSRFSGSGSGTDFTLTISSLQPEDFATYYC"
VL_FR4 = "FGQGTKVEIK"


def _random_aa(length: int, rng: np.random.Generator, bias: Optional[list[str]] = None) -> str:
    """Generate a random amino acid string."""
    pool = bias if bias else ALL_AA
    return "".join(rng.choice(pool, size=length))


def generate_antibody(
    name: str = "syn_ab",
    rng: Optional[np.random.Generator] = None,
) -> AntibodySequence:
    """Generate a synthetic but structurally plausible antibody sequence.

    Builds VH and VL sequences using canonical framework regions with
    randomised CDR loops of realistic length distributions.
    """
    if rng is None:
        rng = np.random.default_rng()

    # CDR lengths (Chothia approximate)
    cdr_lengths = {
        "H1": int(rng.integers(7, 12)),
        "H2": int(rng.integers(5, 9)),
        "H3": int(rng.choice(CDR_H3_LENGTH_DIST, p=np.array(CDR_H3_WEIGHTS) / sum(CDR_H3_WEIGHTS))),
        "L1": int(rng.integers(9, 15)),
        "L2": 3,
        "L3": int(rng.integers(8, 12)),
    }

    cdrs = {
        "H1": _random_aa(cdr_lengths["H1"], rng),
        "H2": _random_aa(cdr_lengths["H2"], rng),
        "H3": _random_aa(cdr_lengths["H3"], rng, bias=AA_HYDROPHOBIC + AA_CHARGED),
        "L1": _random_aa(cdr_lengths["L1"], rng),
        "L2": _random_aa(cdr_lengths["L2"], rng),
        "L3": _random_aa(cdr_lengths["L3"], rng),
    }

    heavy_chain = VH_FR1 + cdrs["H1"] + VH_FR2 + cdrs["H2"] + VH_FR3 + cdrs["H3"] + VH_FR4
    light_chain = VL_FR1 + cdrs["L1"] + VL_FR2 + cdrs["L2"] + VL_FR3 + cdrs["L3"] + VL_FR4
    sequence = heavy_chain + "GGGGS" + light_chain

    return AntibodySequence(
        sequence=sequence,
        name=name,
        heavy_chain=heavy_chain,
        light_chain=light_chain,
        cdr_regions=cdrs,
        version=0,
    )


def generate_antigen(name: str = "syn_ag", length: int = 120, rng: Optional[np.random.Generator] = None) -> AntigenSequence:
    """Generate a synthetic antigen sequence."""
    if rng is None:
        rng = np.random.default_rng()
    sequence = _random_aa(length, rng)
    return AntigenSequence(sequence=sequence, name=name)


def generate_synthetic_dataset(
    n_complexes: int = 200,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> tuple[list[BindingComplex], pd.DataFrame]:
    """Generate a synthetic dataset of Ab–Ag complexes with ΔΔG labels.

    Args:
        n_complexes: Number of synthetic complexes to generate.
        seed: Random seed.
        output_dir: If provided, saves the dataset as CSV + JSON.

    Returns:
        (complexes, dataframe) where dataframe has pdb_id, ddg, binding_score columns.
    """
    rng = np.random.default_rng(seed)
    complexes: list[BindingComplex] = []
    records = []

    logger.info(f"Generating {n_complexes} synthetic Ab–Ag complexes (seed={seed})")

    # One canonical antigen — all antibodies target same epitope (simplified)
    antigen = generate_antigen("syn_ag_001", length=120, rng=rng)

    for i in range(n_complexes):
        ab_name = f"syn_ab_{i:04d}"
        ab = generate_antibody(ab_name, rng=rng)

        # Synthetic ΔΔG: mixture of Gaussian (most neutral/slightly destabilising)
        # plus a tail of good binders (negative ΔΔG)
        mode = rng.choice(["neutral", "binder", "poor"], p=[0.6, 0.25, 0.15])
        if mode == "binder":
            ddg = float(rng.normal(-1.5, 0.8))
        elif mode == "poor":
            ddg = float(rng.normal(3.0, 1.0))
        else:
            ddg = float(rng.normal(0.5, 1.2))

        # Binding score via sigmoid-like transform (matches skempi.py convention)
        binding_score = 1.0 / (1.0 + np.exp(ddg / 2.0))

        ab.version = 0
        complex_ = BindingComplex(
            antibody=ab,
            antigen=antigen,
            ddg=ddg,
        )
        complexes.append(complex_)
        records.append({
            "pdb_id": f"SYN_{i:04d}",
            "antibody_name": ab_name,
            "heavy_chain": ab.heavy_chain,
            "light_chain": ab.light_chain,
            "cdr_H1": ab.cdr_regions.get("H1", ""),
            "cdr_H2": ab.cdr_regions.get("H2", ""),
            "cdr_H3": ab.cdr_regions.get("H3", ""),
            "cdr_L1": ab.cdr_regions.get("L1", ""),
            "cdr_L2": ab.cdr_regions.get("L2", ""),
            "cdr_L3": ab.cdr_regions.get("L3", ""),
            "ddg": ddg,
            "binding_score": binding_score,
        })

    df = pd.DataFrame(records)

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "synthetic_dataset.csv"
        df.to_csv(csv_path, index=False)
        logger.success(f"Saved synthetic dataset → {csv_path}")

    logger.success(
        f"Generated {len(complexes)} complexes. "
        f"Score mean={df['binding_score'].mean():.3f}, std={df['binding_score'].std():.3f}"
    )
    return complexes, df


if __name__ == "__main__":
    out = Path(__file__).parent.parent.parent / "data" / "synthetic"
    complexes, df = generate_synthetic_dataset(n_complexes=500, output_dir=out)
    print(df.describe())
