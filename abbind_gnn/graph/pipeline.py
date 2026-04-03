"""End-to-end graph construction pipeline.

Orchestrates: sequence → ESM-2 embeddings → CDR mask → graph Data object.
This is the entry point used by training, design loop, and API.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from torch_geometric.data import Data
from loguru import logger

from abbind_gnn.data.embeddings import ESM2Embedder, ESMFoldClient, get_embedder, get_esmfold
from abbind_gnn.graph.builder import build_sequence_graph, build_structure_graph
from abbind_gnn.graph.cdr_utils import build_full_cdr_mask, build_cdr_mask
from abbind_gnn.types import AntibodySequence, AntigenSequence
from abbind_gnn.exceptions import GraphConstructionError


def build_complex_graph(
    antibody: AntibodySequence,
    antigen: AntigenSequence,
    embedder: Optional[ESM2Embedder] = None,
    esmfold_client: Optional[ESMFoldClient] = None,
    distance_threshold: float = 8.0,
    interface_threshold: float = 8.0,
) -> Data:
    """Build a PyTorch Geometric graph for an Ab–Ag complex.

    Automatically chooses structure-aware or sequence-only graph based on
    whether ESMFold is enabled and structure prediction succeeds.

    Args:
        antibody: AntibodySequence object with sequence + optional CDR info.
        antigen: AntigenSequence object.
        embedder: ESM2Embedder instance (auto-created if None).
        esmfold_client: ESMFoldClient instance (auto-created if None).
        distance_threshold: Spatial edge cutoff (Å).
        interface_threshold: Interface edge cutoff (Å).

    Returns:
        PyTorch Geometric Data object ready for GNN input.
    """
    if embedder is None:
        embedder = get_embedder()
    if esmfold_client is None:
        esmfold_client = get_esmfold()

    # Resolve sequences to embed
    heavy = antibody.heavy_chain or antibody.sequence
    light = antibody.light_chain or ""
    full_ab_seq = antibody.sequence  # may be heavy+linker+light

    ag_seq = antigen.sequence

    logger.debug(f"Building graph for {antibody.name} | ab_len={len(full_ab_seq)}, ag_len={len(ag_seq)}")

    # ── ESM-2 Embeddings ──────────────────────────────────────────────────────
    sequences_to_embed = [full_ab_seq, ag_seq]
    embeddings = embedder.embed(sequences_to_embed, names=[antibody.name, antigen.name])
    ab_emb, ag_emb = embeddings[0], embeddings[1]  # (L_ab, D), (L_ag, D)

    # ── CDR Mask ──────────────────────────────────────────────────────────────
    if antibody.cdr_regions:
        ab_cdr_mask = build_full_cdr_mask(
            heavy_sequence=heavy,
            light_sequence=light,
            cdr_dict=antibody.cdr_regions,
        )
        # Align mask to full sequence length (handle minor length mismatches)
        ab_cdr_mask = _align_mask(ab_cdr_mask, len(full_ab_seq))
    else:
        # Heuristic CDR mask from Chothia positions
        heavy_mask = build_cdr_mask(heavy, chain="H")
        light_mask = build_cdr_mask(light, chain="L") if light else np.zeros(0, dtype=bool)
        linker = np.zeros(5, dtype=bool) if light else np.zeros(0, dtype=bool)
        ab_cdr_mask = np.concatenate([heavy_mask, linker, light_mask])
        ab_cdr_mask = _align_mask(ab_cdr_mask, len(full_ab_seq))

    # ── Structure prediction (if ESMFold enabled) ─────────────────────────────
    if esmfold_client.is_enabled:
        try:
            ab_coords = _extract_ca_coords_from_pdb(
                esmfold_client.predict_structure(full_ab_seq)
            )
            ag_coords = _extract_ca_coords_from_pdb(
                esmfold_client.predict_structure(ag_seq)
            )
            logger.debug("Using structure-aware graph (ESMFold)")
            return build_structure_graph(
                ab_sequence=full_ab_seq,
                ag_sequence=ag_seq,
                ab_embeddings=ab_emb,
                ag_embeddings=ag_emb,
                ab_coords=ab_coords,
                ag_coords=ag_coords,
                ab_cdr_mask=ab_cdr_mask,
                distance_threshold=distance_threshold,
                interface_threshold=interface_threshold,
            )
        except Exception as e:
            logger.warning(f"ESMFold failed ({e}), falling back to sequence graph")

    # ── Sequence-only graph (fallback / default) ──────────────────────────────
    logger.debug("Using sequence-only graph")
    return build_sequence_graph(
        ab_sequence=full_ab_seq,
        ag_sequence=ag_seq,
        ab_embeddings=ab_emb,
        ag_embeddings=ag_emb,
        ab_cdr_mask=ab_cdr_mask,
        window=3,
    )


def _align_mask(mask: np.ndarray, target_len: int) -> np.ndarray:
    """Align CDR mask to target sequence length by padding/truncating."""
    if len(mask) == target_len:
        return mask
    if len(mask) > target_len:
        return mask[:target_len]
    # Pad with False
    pad = np.zeros(target_len - len(mask), dtype=bool)
    return np.concatenate([mask, pad])


def _extract_ca_coords_from_pdb(pdb_string: Optional[str]) -> np.ndarray:
    """Extract Cα coordinates from a PDB format string.

    Args:
        pdb_string: PDB file content as string.

    Returns:
        Array of shape (n_residues, 3) with Cα xyz coordinates.
    """
    if pdb_string is None:
        raise GraphConstructionError("PDB string is None — structure prediction failed")

    coords = []
    for line in pdb_string.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])

    if not coords:
        raise GraphConstructionError("No Cα atoms found in PDB string")

    return np.array(coords, dtype=np.float32)
