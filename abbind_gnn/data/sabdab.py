"""SAbDab (Structural Antibody Database) loader.

SAbDab provides a curated collection of antibody structures with
annotated heavy/light chains, CDR regions, and antigen information.

We use the SAbDab summary TSV (downloadable via their web API) which
contains metadata + sequences for all deposited antibody structures.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

from abbind_gnn.exceptions import DataError
from abbind_gnn.types import AntibodySequence


# Standard CDR Chothia positions (approximate residue ranges in IMGT numbering)
CHOTHIA_CDR_RANGES = {
    "H1": (26, 32),
    "H2": (52, 56),
    "H3": (95, 102),
    "L1": (24, 34),
    "L2": (50, 56),
    "L3": (89, 97),
}


def load_sabdab(path: str | Path) -> pd.DataFrame:
    """Load SAbDab summary TSV.

    Args:
        path: Path to sabdab_summary.tsv

    Returns:
        DataFrame with columns: pdb, Hchain, Lchain, antigen_chain,
        VHseq, VLseq, antigen_sequence, resolution, etc.
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"SAbDab summary not found: {path}. Run scripts/download_data.py first.")

    logger.info(f"Loading SAbDab summary from {path}")

    # SAbDab summary is tab-separated
    df = pd.read_csv(path, sep="\t", low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    logger.info(f"SAbDab raw: {len(df)} entries, {df.columns.tolist()[:10]}...")

    # Filter: keep entries with both heavy and light chain sequences
    seq_cols = [c for c in df.columns if "sequence" in c.lower() or "seq" in c.lower()]
    logger.info(f"Sequence columns found: {seq_cols}")

    # Standard SAbDab column names
    heavy_col = next((c for c in df.columns if c.lower() in ("vh", "vhseq", "heavy_seq")), None)
    light_col = next((c for c in df.columns if c.lower() in ("vl", "vlseq", "light_seq")), None)

    if heavy_col and light_col:
        df = df.dropna(subset=[heavy_col, light_col])
        df = df.rename(columns={heavy_col: "heavy_seq", light_col: "light_seq"})
        logger.info(f"After filtering for paired sequences: {len(df)} entries")
    else:
        logger.warning("Could not find heavy/light sequence columns; returning raw dataframe")

    # Keep resolution < 3.5 Å for structure quality
    if "resolution" in df.columns:
        df["resolution"] = pd.to_numeric(df["resolution"], errors="coerce")
        df_high_res = df[df["resolution"] < 3.5]
        logger.info(f"After resolution filter (<3.5Å): {len(df_high_res)} entries")
        df = df_high_res

    df = df.reset_index(drop=True)
    logger.success(f"SAbDab loaded: {len(df)} antibody entries")
    return df


def sabdab_to_antibody_sequences(df: pd.DataFrame) -> list[AntibodySequence]:
    """Convert SAbDab dataframe rows to AntibodySequence objects."""
    antibodies: list[AntibodySequence] = []

    heavy_col = "heavy_seq" if "heavy_seq" in df.columns else None
    light_col = "light_seq" if "light_seq" in df.columns else None
    pdb_col = "pdb" if "pdb" in df.columns else df.columns[0]

    for _, row in df.iterrows():
        pdb_id = str(row.get(pdb_col, "unknown")).upper()
        heavy = str(row[heavy_col]).strip() if heavy_col and pd.notna(row.get(heavy_col)) else ""
        light = str(row[light_col]).strip() if light_col and pd.notna(row.get(light_col)) else ""

        if not heavy and not light:
            continue

        # Combined sequence: heavy + light (separated by G4S linker proxy)
        sequence = heavy + ("GGGGS" + light if light else "")

        ab = AntibodySequence(
            sequence=sequence,
            name=pdb_id,
            heavy_chain=heavy,
            light_chain=light,
        )
        antibodies.append(ab)

    logger.info(f"Converted {len(antibodies)} SAbDab entries to AntibodySequence objects")
    return antibodies
