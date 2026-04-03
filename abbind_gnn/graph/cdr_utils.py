"""CDR region identification and masking utilities.

Identifies CDR (Complementarity Determining Region) loops in antibody
sequences using the IMGT/Chothia numbering heuristics on raw VH/VL sequences.

For sequences not run through a full numbering scheme (like ANARCI), we
use length-based and motif-based heuristics to approximate CDR positions.
This is sufficient for portfolio purposes; production systems would use
ANARCI or AbNum for precise numbering.

CDR positions (Chothia, approximate):
    VH: H1 (26–32), H2 (52–56), H3 (95–102)
    VL: L1 (24–34), L2 (50–56), L3 (89–97)
"""

from __future__ import annotations

from typing import Optional
import re
import numpy as np


# Approximate Chothia CDR positions in canonical VH/VL sequences
# These are 0-indexed ranges [start, end) in the framework-aligned sequence
CHOTHIA_VH_CDRS = {
    "H1": (26, 32),
    "H2": (52, 56),
    "H3": (95, 102),
}

CHOTHIA_VL_CDRS = {
    "L1": (24, 34),
    "L2": (50, 56),
    "L3": (89, 97),
}

# Framework region lengths guide (canonical VH domain ~120 aa, VL ~110 aa)
VH_CANONICAL_LENGTH = 120
VL_CANONICAL_LENGTH = 110

# Known conserved framework motifs for alignment anchoring
VH_MOTIFS = {
    "cys23": r"C.{1,3}[ST]",           # Cys23 — start of H1
    "trp36": r"W[VL]R",                 # Trp36 — end of H1 / start of FR2
    "cys92": r"C[A-Z]{1,2}[AMRD]",     # Cys92 — before H3
}


def build_cdr_mask(
    sequence: str,
    chain: str = "H",
    cdr_dict: Optional[dict[str, str]] = None,
) -> np.ndarray:
    """Build a boolean mask of CDR residues for a given VH or VL sequence.

    If cdr_dict is provided (from synthetic.py or SAbDab), residues are
    located by exact subsequence matching. Otherwise, Chothia position
    heuristics are used.

    Args:
        sequence: Full VH or VL amino acid sequence.
        chain: "H" for heavy chain, "L" for light chain.
        cdr_dict: Optional dict mapping CDR names to sequences,
                  e.g. {"H1": "GFTFSSYA", "H2": "ISGS", "H3": "ARDNY"}.

    Returns:
        Boolean mask of shape (len(sequence),) — True at CDR positions.
    """
    mask = np.zeros(len(sequence), dtype=bool)

    if cdr_dict:
        # Locate CDR subsequences by exact match
        for cdr_name, cdr_seq in cdr_dict.items():
            # Only process CDRs belonging to this chain
            if chain == "H" and not cdr_name.startswith("H"):
                continue
            if chain == "L" and not cdr_name.startswith("L"):
                continue

            if not cdr_seq or cdr_seq == "nan":
                continue

            pos = sequence.find(cdr_seq)
            if pos >= 0:
                mask[pos: pos + len(cdr_seq)] = True

    else:
        # Heuristic Chothia positions
        cdr_positions = CHOTHIA_VH_CDRS if chain == "H" else CHOTHIA_VL_CDRS
        seq_len = len(sequence)

        for cdr_name, (start, end) in cdr_positions.items():
            # Scale positions to actual sequence length
            scale = seq_len / (VH_CANONICAL_LENGTH if chain == "H" else VL_CANONICAL_LENGTH)
            s = min(int(start * scale), seq_len - 1)
            e = min(int(end * scale) + 1, seq_len)
            mask[s:e] = True

    return mask


def build_full_cdr_mask(
    heavy_sequence: str,
    light_sequence: str,
    cdr_dict: Optional[dict[str, str]] = None,
) -> np.ndarray:
    """Build CDR mask for full Ab sequence (heavy + G4S linker + light).

    Args:
        heavy_sequence: VH sequence.
        light_sequence: VL sequence.
        cdr_dict: Optional CDR sequences dict.

    Returns:
        Boolean mask of shape (L_heavy + 5 + L_light,) — True at CDR positions.
        The 5 'GGGGS' linker positions are not CDR.
    """
    heavy_mask = build_cdr_mask(heavy_sequence, chain="H", cdr_dict=cdr_dict)
    light_mask = build_cdr_mask(light_sequence, chain="L", cdr_dict=cdr_dict)
    linker_mask = np.zeros(5, dtype=bool)  # G4S linker
    return np.concatenate([heavy_mask, linker_mask, light_mask])


def get_cdr_residues(sequence: str, cdr_mask: np.ndarray) -> dict[str, list[int]]:
    """Return residue indices for each CDR region.

    Returns:
        Dict of CDR name → list of residue indices.
        (Uses positional grouping since we don't have explicit CDR names here.)
    """
    indices = np.where(cdr_mask)[0].tolist()
    # Group consecutive indices into CDR segments
    if not indices:
        return {}

    segments = {}
    seg_idx = 0
    current_seg = [indices[0]]

    for prev, curr in zip(indices, indices[1:]):
        if curr == prev + 1:
            current_seg.append(curr)
        else:
            segments[f"CDR_{seg_idx}"] = current_seg
            seg_idx += 1
            current_seg = [curr]
    segments[f"CDR_{seg_idx}"] = current_seg

    return segments
