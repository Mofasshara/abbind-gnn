"""Residue-level graph construction for antibody–antigen complexes.

Builds PyTorch Geometric Data objects from ESM-2 embeddings and optional
3D coordinates (from PDB or ESMFold). When no structure is available,
falls back to sequence-only graphs with sequential connectivity.

Node features:
    - ESM-2 per-residue embedding (1280-dim)
    - Chain indicator (0=antibody, 1=antigen)
    - CDR region indicator (0=framework, 1=CDR)
    - Relative position in chain (normalised 0–1)

Edge types:
    - Sequential: connects residues i ↔ i+1 along each chain
    - Spatial: connects residue pairs within distance_threshold Å (needs coords)
    - Interface: cross-chain edges between Ab and Ag residues within interface_threshold Å

Edge features:
    - Distance (normalised)
    - Edge type one-hot: [sequential, spatial, interface]
    - Relative position difference
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data
from loguru import logger

from abbind_gnn.exceptions import GraphConstructionError
from abbind_gnn.types import AntibodySequence, AntigenSequence


# Edge type indices (for one-hot encoding)
EDGE_SEQUENTIAL = 0
EDGE_SPATIAL = 1
EDGE_INTERFACE = 2
N_EDGE_TYPES = 3


def build_sequence_graph(
    ab_sequence: str,
    ag_sequence: str,
    ab_embeddings: np.ndarray,   # (L_ab, D)
    ag_embeddings: np.ndarray,   # (L_ag, D)
    ab_cdr_mask: Optional[np.ndarray] = None,  # (L_ab,) bool
    window: int = 3,             # connect residues within ±window along sequence
) -> Data:
    """Build a sequence-only graph (no 3D structure required).

    Used as fallback when ESMFold is disabled. Connectivity is based on
    sequential proximity within each chain + full cross-chain interface
    connections (all Ab residues ↔ all Ag residues, representing the
    binding interface under maximum uncertainty).

    Args:
        ab_sequence: Antibody amino acid sequence.
        ag_sequence: Antigen amino acid sequence.
        ab_embeddings: ESM-2 per-residue embeddings for antibody, shape (L_ab, D).
        ag_embeddings: ESM-2 per-residue embeddings for antigen, shape (L_ag, D).
        ab_cdr_mask: Boolean mask marking CDR residues in antibody. Shape (L_ab,).
        window: Sequential connectivity window size.

    Returns:
        PyTorch Geometric Data object.
    """
    L_ab = len(ab_sequence)
    L_ag = len(ag_sequence)
    L_total = L_ab + L_ag
    D = ab_embeddings.shape[1]

    if ab_embeddings.shape[0] != L_ab:
        raise GraphConstructionError(
            f"Antibody embedding length {ab_embeddings.shape[0]} != sequence length {L_ab}"
        )
    if ag_embeddings.shape[0] != L_ag:
        raise GraphConstructionError(
            f"Antigen embedding length {ag_embeddings.shape[0]} != sequence length {L_ag}"
        )

    # ── Node features ────────────────────────────────────────────────────────
    node_feats = np.zeros((L_total, D + 3), dtype=np.float32)

    # ESM-2 embeddings
    node_feats[:L_ab, :D] = ab_embeddings
    node_feats[L_ab:, :D] = ag_embeddings

    # Chain indicator (D+0): 0=Ab, 1=Ag
    node_feats[L_ab:, D] = 1.0

    # CDR indicator (D+1)
    if ab_cdr_mask is not None:
        node_feats[:L_ab, D + 1] = ab_cdr_mask.astype(np.float32)

    # Relative position in chain (D+2): normalised 0–1
    ab_pos = np.arange(L_ab, dtype=np.float32) / max(L_ab - 1, 1)
    ag_pos = np.arange(L_ag, dtype=np.float32) / max(L_ag - 1, 1)
    node_feats[:L_ab, D + 2] = ab_pos
    node_feats[L_ab:, D + 2] = ag_pos

    # ── Edges ─────────────────────────────────────────────────────────────────
    src_list, dst_list = [], []
    edge_type_list = []

    # Sequential edges within antibody
    for i in range(L_ab):
        for delta in range(1, window + 1):
            j = i + delta
            if j < L_ab:
                src_list += [i, j]
                dst_list += [j, i]
                edge_type_list += [EDGE_SEQUENTIAL, EDGE_SEQUENTIAL]

    # Sequential edges within antigen
    for i in range(L_ag):
        for delta in range(1, window + 1):
            j = i + delta
            if j < L_ag:
                gi, gj = L_ab + i, L_ab + j
                src_list += [gi, gj]
                dst_list += [gj, gi]
                edge_type_list += [EDGE_SEQUENTIAL, EDGE_SEQUENTIAL]

    # Interface edges: connect all Ab CDR residues to all Ag residues
    # When no structure is available this is a conservative over-connection
    # that lets the GNN figure out which contacts matter via attention
    cdr_indices = np.where(ab_cdr_mask)[0] if ab_cdr_mask is not None else np.arange(L_ab)
    for i in cdr_indices:
        for j in range(L_ag):
            gj = L_ab + j
            src_list += [i, gj]
            dst_list += [gj, i]
            edge_type_list += [EDGE_INTERFACE, EDGE_INTERFACE]

    # Build edge tensors
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    # Edge features: one-hot edge type
    n_edges = len(edge_type_list)
    edge_attr = torch.zeros(n_edges, N_EDGE_TYPES, dtype=torch.float32)
    for k, etype in enumerate(edge_type_list):
        edge_attr[k, etype] = 1.0

    return Data(
        x=torch.tensor(node_feats, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=L_total,
        ab_mask=torch.zeros(L_total, dtype=torch.bool).index_fill_(0, torch.arange(L_ab), True),
        ag_mask=torch.zeros(L_total, dtype=torch.bool).index_fill_(0, torch.arange(L_ab, L_total), True),
        cdr_mask=torch.tensor(
            np.concatenate([ab_cdr_mask if ab_cdr_mask is not None else np.zeros(L_ab, dtype=bool),
                            np.zeros(L_ag, dtype=bool)]),
            dtype=torch.bool,
        ),
        L_ab=L_ab,
        L_ag=L_ag,
    )


def build_structure_graph(
    ab_sequence: str,
    ag_sequence: str,
    ab_embeddings: np.ndarray,   # (L_ab, D)
    ag_embeddings: np.ndarray,   # (L_ag, D)
    ab_coords: np.ndarray,       # (L_ab, 3) Cα coordinates
    ag_coords: np.ndarray,       # (L_ag, 3) Cα coordinates
    ab_cdr_mask: Optional[np.ndarray] = None,
    distance_threshold: float = 8.0,
    interface_threshold: float = 8.0,
) -> Data:
    """Build a structure-aware graph using 3D Cα coordinates.

    Adds spatial edges (intra-chain within distance_threshold) and
    interface edges (cross-chain within interface_threshold) based on
    real 3D distances.

    Args:
        ab_sequence: Antibody sequence.
        ag_sequence: Antigen sequence.
        ab_embeddings: ESM-2 embeddings for antibody (L_ab, D).
        ag_embeddings: ESM-2 embeddings for antigen (L_ag, D).
        ab_coords: Cα coordinates for antibody (L_ab, 3).
        ag_coords: Cα coordinates for antigen (L_ag, 3).
        ab_cdr_mask: Bool CDR mask for antibody (L_ab,).
        distance_threshold: Spatial edge cutoff (Å).
        interface_threshold: Interface edge cutoff (Å).

    Returns:
        PyTorch Geometric Data object with spatial edges.
    """
    L_ab = len(ab_sequence)
    L_ag = len(ag_sequence)
    L_total = L_ab + L_ag
    D = ab_embeddings.shape[1]

    # ── Node features ────────────────────────────────────────────────────────
    node_feats = np.zeros((L_total, D + 3), dtype=np.float32)
    node_feats[:L_ab, :D] = ab_embeddings
    node_feats[L_ab:, :D] = ag_embeddings
    node_feats[L_ab:, D] = 1.0  # chain indicator

    if ab_cdr_mask is not None:
        node_feats[:L_ab, D + 1] = ab_cdr_mask.astype(np.float32)

    ab_pos = np.arange(L_ab, dtype=np.float32) / max(L_ab - 1, 1)
    ag_pos = np.arange(L_ag, dtype=np.float32) / max(L_ag - 1, 1)
    node_feats[:L_ab, D + 2] = ab_pos
    node_feats[L_ab:, D + 2] = ag_pos

    # ── Edges ─────────────────────────────────────────────────────────────────
    src_list, dst_list = [], []
    edge_type_list = []
    edge_dist_list = []

    # 1. Sequential edges (always add ±1 connectivity for gradient flow)
    for i in range(L_ab - 1):
        src_list += [i, i + 1]; dst_list += [i + 1, i]
        edge_type_list += [EDGE_SEQUENTIAL, EDGE_SEQUENTIAL]
        edge_dist_list += [1.0, 1.0]

    for i in range(L_ag - 1):
        gi, gj = L_ab + i, L_ab + i + 1
        src_list += [gi, gj]; dst_list += [gj, gi]
        edge_type_list += [EDGE_SEQUENTIAL, EDGE_SEQUENTIAL]
        edge_dist_list += [1.0, 1.0]

    # 2. Spatial edges within antibody
    ab_dists = _pairwise_distances(ab_coords)  # (L_ab, L_ab)
    ab_pairs = np.argwhere((ab_dists < distance_threshold) & (ab_dists > 0))
    for i, j in ab_pairs:
        src_list += [int(i), int(j)]
        dst_list += [int(j), int(i)]
        edge_type_list += [EDGE_SPATIAL, EDGE_SPATIAL]
        d = float(ab_dists[i, j]) / distance_threshold  # normalised
        edge_dist_list += [d, d]

    # 3. Spatial edges within antigen
    ag_dists = _pairwise_distances(ag_coords)
    ag_pairs = np.argwhere((ag_dists < distance_threshold) & (ag_dists > 0))
    for i, j in ag_pairs:
        gi, gj = L_ab + int(i), L_ab + int(j)
        src_list += [gi, gj]; dst_list += [gj, gi]
        edge_type_list += [EDGE_SPATIAL, EDGE_SPATIAL]
        d = float(ag_dists[i, j]) / distance_threshold
        edge_dist_list += [d, d]

    # 4. Interface edges (cross-chain)
    cross_dists = _cross_pairwise_distances(ab_coords, ag_coords)  # (L_ab, L_ag)
    interface_pairs = np.argwhere(cross_dists < interface_threshold)
    for i, j in interface_pairs:
        gi, gj = int(i), L_ab + int(j)
        src_list += [gi, gj]; dst_list += [gj, gi]
        edge_type_list += [EDGE_INTERFACE, EDGE_INTERFACE]
        d = float(cross_dists[i, j]) / interface_threshold
        edge_dist_list += [d, d]

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    # Edge features: one-hot type (3) + normalised distance (1) = 4-dim
    n_edges = len(edge_type_list)
    edge_attr = torch.zeros(n_edges, N_EDGE_TYPES + 1, dtype=torch.float32)
    for k, etype in enumerate(edge_type_list):
        edge_attr[k, etype] = 1.0
        edge_attr[k, N_EDGE_TYPES] = edge_dist_list[k]

    return Data(
        x=torch.tensor(node_feats, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=L_total,
        ab_mask=torch.zeros(L_total, dtype=torch.bool).index_fill_(0, torch.arange(L_ab), True),
        ag_mask=torch.zeros(L_total, dtype=torch.bool).index_fill_(0, torch.arange(L_ab, L_total), True),
        cdr_mask=torch.tensor(
            np.concatenate([ab_cdr_mask if ab_cdr_mask is not None else np.zeros(L_ab, dtype=bool),
                            np.zeros(L_ag, dtype=bool)]),
            dtype=torch.bool,
        ),
        L_ab=L_ab,
        L_ag=L_ag,
    )


def _pairwise_distances(coords: np.ndarray) -> np.ndarray:
    """Compute (N, N) pairwise Euclidean distance matrix."""
    diff = coords[:, None, :] - coords[None, :, :]  # (N, N, 3)
    return np.sqrt((diff ** 2).sum(axis=-1))


def _cross_pairwise_distances(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    """Compute (N_a, N_b) cross-pairwise distance matrix."""
    diff = coords_a[:, None, :] - coords_b[None, :, :]  # (N_a, N_b, 3)
    return np.sqrt((diff ** 2).sum(axis=-1))
