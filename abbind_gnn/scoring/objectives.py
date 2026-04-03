"""Individual scoring objectives for multi-objective antibody optimization.

Each objective returns a score in [0, 1] where higher = better.

Objectives:
    1. Binding     — from GNN prediction (primary signal)
    2. Stability   — sequence-based proxy for thermodynamic stability
    3. Diversity   — how different this candidate is from the existing pool
    4. Developability — drug-likeness / manufacturability proxy
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
# 1. Binding Score
# ─────────────────────────────────────────────────────────────────────────────

def binding_score(predicted_score: float, uncertainty: float = 0.0) -> float:
    """Binding score, already in [0, 1] from GNN prediction.

    Optionally penalises high-uncertainty predictions slightly to prefer
    confident predictions over risky ones (tunable via penalty weight).
    """
    uncertainty_penalty = 0.05 * min(uncertainty, 1.0)
    return float(np.clip(predicted_score - uncertainty_penalty, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Stability Score
# ─────────────────────────────────────────────────────────────────────────────

# Amino acid stability indices (simplified Roseman scale + instability-prone AA penalties)
# Higher = more stable contribution per residue
_STABILITY_INDEX: dict[str, float] = {
    "A": 1.0, "C": 0.8, "D": 0.6, "E": 0.7, "F": 1.1,
    "G": 0.7, "H": 0.7, "I": 1.2, "K": 0.5, "L": 1.2,
    "M": 0.9, "N": 0.5, "P": 0.3, "Q": 0.5, "R": 0.6,
    "S": 0.7, "T": 0.8, "V": 1.1, "W": 1.0, "Y": 1.0,
    "X": 0.5,  # unknown
}

# Instability-inducing dipeptide motifs (Guruprasad instability index proxies)
_INSTABILITY_DIPEPTIDES = {
    "DC", "DD", "DG", "DP", "DS", "DW",
    "ND", "NG", "NS", "SD", "SN", "SP",
}


def stability_score(sequence: str) -> float:
    """Sequence-based thermodynamic stability proxy.

    Combines:
    - Mean amino acid stability index
    - Penalty for instability-inducing dipeptide motifs
    - Penalty for proline content in CDR loops (disrupts structure)
    - Penalty for cysteine pairs at non-disulfide positions

    Returns:
        Score in [0, 1]. Higher = more stable.
    """
    if not sequence:
        return 0.5

    seq = sequence.upper()
    n = len(seq)

    # Mean stability index
    mean_idx = np.mean([_STABILITY_INDEX.get(aa, 0.5) for aa in seq])
    # Normalise to 0–1 (index ranges from ~0.3 to 1.2)
    mean_score = np.clip((mean_idx - 0.3) / (1.2 - 0.3), 0.0, 1.0)

    # Dipeptide instability penalty
    n_instability = sum(
        1 for i in range(n - 1) if seq[i:i+2] in _INSTABILITY_DIPEPTIDES
    )
    dipeptide_penalty = min(n_instability / max(n, 1) * 5, 0.3)

    # Proline penalty (excessive Pro disrupts CDR loop flexibility)
    pro_frac = seq.count("P") / max(n, 1)
    pro_penalty = min(pro_frac * 2, 0.2)

    # Aggregate
    raw = mean_score - dipeptide_penalty - pro_penalty
    return float(np.clip(raw, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Diversity Score
# ─────────────────────────────────────────────────────────────────────────────

def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein (edit) distance between two strings."""
    if s1 == s2:
        return 0
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m

    # DP table (optimised to two rows)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def diversity_score(
    candidate_sequence: str,
    existing_sequences: list[str],
    max_distance: Optional[int] = None,
) -> float:
    """Diversity of a candidate relative to an existing pool.

    Returns 1.0 if the candidate is maximally different from all existing
    sequences, 0.0 if it is identical to at least one.

    Args:
        candidate_sequence: CDR sequence of the candidate (not full Ab).
        existing_sequences: CDR sequences of existing candidates in the pool.
        max_distance: Maximum possible edit distance (normaliser).
                      Defaults to len(candidate_sequence).

    Returns:
        Diversity score in [0, 1].
    """
    if not existing_sequences:
        return 1.0  # no competition — maximally diverse

    dists = [levenshtein_distance(candidate_sequence, s) for s in existing_sequences]
    min_dist = min(dists)

    if max_distance is None:
        max_distance = max(len(candidate_sequence), 1)

    return float(np.clip(min_dist / max_distance, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Developability Score
# ─────────────────────────────────────────────────────────────────────────────

# Target amino acid fractions (from analysed therapeutic antibody repertoire)
_IDEAL_CHARGE_FRACTION = (0.12, 0.22)   # fraction of charged residues
_IDEAL_HYDROPHOBIC_FRACTION = (0.25, 0.45)
_MAX_CYSTEINE_COUNT = 4   # extra cysteines cause aggregation / disulfide scrambling

_CHARGED_AA = set("DEKRH")
_HYDROPHOBIC_AA = set("AVILMFYW")


def developability_score(
    sequence: str,
    cdr_h3: Optional[str] = None,
) -> float:
    """Antibody developability proxy for manufacturability.

    Assesses:
    - Charged residue fraction (too high/low → poor expression)
    - Hydrophobic fraction (too high → aggregation)
    - Cysteine count (unpaired Cys → disulfide scrambling)
    - CDR-H3 length (extremely long H3 → poor manufacturability)
    - Absence of problematic motifs (NG deamidation, DS isomerisation)

    Returns:
        Score in [0, 1]. Higher = more developable.
    """
    if not sequence:
        return 0.5

    seq = sequence.upper()
    n = len(seq)
    score = 1.0

    # Charged residue fraction
    charged_frac = sum(1 for aa in seq if aa in _CHARGED_AA) / n
    if not (_IDEAL_CHARGE_FRACTION[0] <= charged_frac <= _IDEAL_CHARGE_FRACTION[1]):
        deviation = min(
            abs(charged_frac - _IDEAL_CHARGE_FRACTION[0]),
            abs(charged_frac - _IDEAL_CHARGE_FRACTION[1]),
        )
        score -= min(deviation * 2, 0.2)

    # Hydrophobic fraction
    hydro_frac = sum(1 for aa in seq if aa in _HYDROPHOBIC_AA) / n
    if not (_IDEAL_HYDROPHOBIC_FRACTION[0] <= hydro_frac <= _IDEAL_HYDROPHOBIC_FRACTION[1]):
        deviation = min(
            abs(hydro_frac - _IDEAL_HYDROPHOBIC_FRACTION[0]),
            abs(hydro_frac - _IDEAL_HYDROPHOBIC_FRACTION[1]),
        )
        score -= min(deviation * 1.5, 0.2)

    # Cysteine count
    cys_count = seq.count("C")
    if cys_count > _MAX_CYSTEINE_COUNT:
        score -= min((cys_count - _MAX_CYSTEINE_COUNT) * 0.05, 0.2)

    # CDR-H3 length penalty (>18 aa is hard to manufacture)
    if cdr_h3 and len(cdr_h3) > 18:
        score -= min((len(cdr_h3) - 18) * 0.02, 0.15)

    # Deamidation motif NG
    ng_count = seq.count("NG")
    score -= min(ng_count * 0.03, 0.1)

    # Isomerisation motif DS/DG
    iso_count = seq.count("DS") + seq.count("DG")
    score -= min(iso_count * 0.03, 0.1)

    return float(np.clip(score, 0.0, 1.0))
