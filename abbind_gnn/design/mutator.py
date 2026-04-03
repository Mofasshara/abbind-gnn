"""Antibody CDR mutation engine.

Generates new antibody candidates by mutating CDR regions of a seed antibody.
Focuses on CDR-H3 (the primary binding determinant) while supporting
mutations across all six CDR loops.

Mutation strategies:
    random      — replace CDR residue with any amino acid
    conservative — replace with physicochemically similar amino acid
    hotspot      — bias mutations toward positions with highest predicted impact

All mutations track their lineage (parent sequence + mutation list) for
full design history logging.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Optional, Literal

import numpy as np
from loguru import logger

from abbind_gnn.types import AntibodySequence
from abbind_gnn.data.synthetic import ALL_AA, AA_HYDROPHOBIC, AA_POLAR, AA_CHARGED


# Physicochemical class groupings for conservative mutations
_PHYS_CLASSES: list[list[str]] = [
    list("LIFMVWAY"),   # Hydrophobic/aromatic
    list("ST"),          # Hydroxyl
    list("NQ"),          # Amide
    list("KRH"),         # Positively charged
    list("DE"),          # Negatively charged
    list("G"),           # Glycine (special)
    list("P"),           # Proline (special)
    list("C"),           # Cysteine (special)
]

# Build reverse lookup: AA → class members
_AA_TO_CLASS: dict[str, list[str]] = {}
for cls in _PHYS_CLASSES:
    for aa in cls:
        _AA_TO_CLASS[aa] = cls

# CDR regions in priority order (H3 first — highest design impact)
CDR_PRIORITY = ["H3", "H1", "H2", "L3", "L1", "L2"]


def mutate_antibody(
    antibody: AntibodySequence,
    mutation_rate: float = 0.2,
    strategy: Literal["random", "conservative", "hotspot"] = "random",
    focus_cdr: str = "H3",
    focus_weight: float = 0.7,
    attention_weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> AntibodySequence:
    """Generate one mutated antibody from a seed.

    Args:
        antibody: Seed AntibodySequence.
        mutation_rate: Fraction of CDR residues to mutate per CDR.
        strategy: Mutation strategy ("random", "conservative", "hotspot").
        focus_cdr: CDR to prioritise with higher mutation probability.
        focus_weight: Probability that a mutation is drawn from focus_cdr.
        attention_weights: Optional per-residue attention from GNN predictor.
                           If provided with "hotspot" strategy, biases mutations
                           toward high-attention positions.
        rng: Random number generator. Created if None.

    Returns:
        New AntibodySequence with mutations applied.
    """
    if rng is None:
        rng = np.random.default_rng()

    if not antibody.cdr_regions:
        logger.warning(f"Antibody {antibody.name} has no CDR regions — generating random mutations on full sequence")
        return _mutate_sequence_randomly(antibody, mutation_rate, strategy, rng)

    new_cdrs = deepcopy(antibody.cdr_regions)
    mutations_applied: list[str] = []

    for cdr_name in CDR_PRIORITY:
        if cdr_name not in new_cdrs:
            continue

        cdr_seq = new_cdrs[cdr_name]
        if not cdr_seq or cdr_seq == "nan":
            continue

        # Determine effective mutation rate: boost for focus CDR
        if cdr_name == focus_cdr:
            effective_rate = mutation_rate * (1 + focus_weight)
        else:
            effective_rate = mutation_rate * (1 - focus_weight / len(CDR_PRIORITY))

        effective_rate = float(np.clip(effective_rate, 0.0, 1.0))

        # Get attention weights for this CDR if available (hotspot strategy)
        cdr_attn = None
        if strategy == "hotspot" and attention_weights is not None:
            cdr_start = _find_cdr_start(antibody.sequence, cdr_seq)
            if cdr_start >= 0:
                cdr_attn = attention_weights[cdr_start: cdr_start + len(cdr_seq)]

        mutated_cdr, cdr_mutations = _mutate_cdr(
            cdr_name=cdr_name,
            cdr_seq=cdr_seq,
            rate=effective_rate,
            strategy=strategy,
            attention=cdr_attn,
            rng=rng,
        )
        new_cdrs[cdr_name] = mutated_cdr
        mutations_applied.extend(cdr_mutations)

    # Rebuild full antibody sequence from mutated CDRs
    new_heavy, new_light = _rebuild_chains(antibody, new_cdrs)
    new_sequence = new_heavy + ("GGGGS" + new_light if new_light else "")

    version = antibody.version + 1
    name = f"{antibody.name}_v{version}"

    return AntibodySequence(
        sequence=new_sequence,
        name=name,
        heavy_chain=new_heavy,
        light_chain=new_light,
        cdr_regions=new_cdrs,
        version=version,
        parent_name=antibody.name,
        mutations=mutations_applied,
    )


def generate_population(
    seed: AntibodySequence,
    n_candidates: int = 50,
    mutation_rate: float = 0.2,
    strategy: Literal["random", "conservative", "hotspot"] = "random",
    focus_cdr: str = "H3",
    attention_weights: Optional[np.ndarray] = None,
    seed_value: Optional[int] = None,
) -> list[AntibodySequence]:
    """Generate a population of mutated candidates from a seed antibody.

    Args:
        seed: Seed antibody.
        n_candidates: Number of candidates to generate.
        mutation_rate: Per-CDR mutation rate.
        strategy: Mutation strategy.
        focus_cdr: CDR to focus mutations on.
        attention_weights: Optional attention weights for hotspot strategy.
        seed_value: RNG seed for reproducibility.

    Returns:
        List of n_candidates mutated AntibodySequence objects.
    """
    rng = np.random.default_rng(seed_value)
    candidates: list[AntibodySequence] = []

    logger.info(
        f"Generating {n_candidates} candidates from {seed.name} "
        f"(strategy={strategy}, focus={focus_cdr}, rate={mutation_rate:.2f})"
    )

    for i in range(n_candidates):
        candidate = mutate_antibody(
            antibody=seed,
            mutation_rate=mutation_rate,
            strategy=strategy,
            focus_cdr=focus_cdr,
            attention_weights=attention_weights,
            rng=rng,
        )
        # Ensure unique names per batch
        candidate.name = f"{seed.name}_gen{i:04d}"
        candidates.append(candidate)

    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mutate_cdr(
    cdr_name: str,
    cdr_seq: str,
    rate: float,
    strategy: str,
    attention: Optional[np.ndarray],
    rng: np.random.Generator,
) -> tuple[str, list[str]]:
    """Mutate a single CDR sequence. Returns (new_seq, mutation_list)."""
    seq = list(cdr_seq)
    n = len(seq)
    mutations: list[str] = []

    # Compute per-position mutation probability
    if strategy == "hotspot" and attention is not None and len(attention) == n:
        # Normalise attention to probabilities
        attn = np.array(attention, dtype=np.float64)
        attn = attn - attn.min() + 1e-6
        probs = (attn / attn.sum()) * n * rate
        probs = np.clip(probs, 0.0, 1.0)
    else:
        probs = np.full(n, rate)

    for i in range(n):
        if rng.random() < probs[i]:
            orig = seq[i]
            if strategy == "conservative":
                candidates = _AA_TO_CLASS.get(orig, ALL_AA)
                candidates = [aa for aa in candidates if aa != orig]
                if not candidates:
                    candidates = ALL_AA
            else:  # random or hotspot
                candidates = [aa for aa in ALL_AA if aa != orig]

            new_aa = rng.choice(candidates)
            seq[i] = new_aa
            mutations.append(f"{cdr_name}{i+1}{orig}→{new_aa}")

    return "".join(seq), mutations


def _rebuild_chains(antibody: AntibodySequence, new_cdrs: dict[str, str]) -> tuple[str, str]:
    """Rebuild heavy/light chain sequences by substituting mutated CDRs."""
    from abbind_gnn.data.synthetic import VH_FR1, VH_FR2, VH_FR3, VH_FR4
    from abbind_gnn.data.synthetic import VL_FR1, VL_FR2, VL_FR3, VL_FR4

    # If original chains are available, replace CDRs in-place
    heavy = antibody.heavy_chain or ""
    light = antibody.light_chain or ""

    for cdr_name, new_seq in new_cdrs.items():
        orig_seq = antibody.cdr_regions.get(cdr_name, "")
        if not orig_seq:
            continue

        # Replace CDR in heavy chain
        if cdr_name.startswith("H") and heavy and orig_seq in heavy:
            heavy = heavy.replace(orig_seq, new_seq, 1)

        # Replace CDR in light chain
        elif cdr_name.startswith("L") and light and orig_seq in light:
            light = light.replace(orig_seq, new_seq, 1)

    # If chains couldn't be rebuilt (new CDR length differs), reconstruct from templates
    if not heavy:
        heavy = (
            VH_FR1
            + new_cdrs.get("H1", "GYTFTSY")
            + VH_FR2
            + new_cdrs.get("H2", "INPSGG")
            + VH_FR3
            + new_cdrs.get("H3", "ARYYYYGMDV")
            + VH_FR4
        )
    if not light:
        light = (
            VL_FR1
            + new_cdrs.get("L1", "QSISSY")
            + VL_FR2
            + new_cdrs.get("L2", "AAS")
            + VL_FR3
            + new_cdrs.get("L3", "QQSYSTP")
            + VL_FR4
        )

    return heavy, light


def _mutate_sequence_randomly(
    antibody: AntibodySequence,
    rate: float,
    strategy: str,
    rng: np.random.Generator,
) -> AntibodySequence:
    """Fallback: mutate full sequence when no CDR annotations available."""
    seq = list(antibody.sequence)
    mutations: list[str] = []

    for i in range(len(seq)):
        if rng.random() < rate:
            orig = seq[i]
            if strategy == "conservative":
                candidates = [aa for aa in _AA_TO_CLASS.get(orig, ALL_AA) if aa != orig] or ALL_AA
            else:
                candidates = [aa for aa in ALL_AA if aa != orig]
            new_aa = rng.choice(candidates)
            seq[i] = new_aa
            mutations.append(f"pos{i+1}{orig}→{new_aa}")

    new_seq = "".join(seq)
    version = antibody.version + 1
    return AntibodySequence(
        sequence=new_seq,
        name=f"{antibody.name}_v{version}",
        version=version,
        parent_name=antibody.name,
        mutations=mutations,
    )


def _find_cdr_start(full_sequence: str, cdr_seq: str) -> int:
    """Find the start position of a CDR in the full sequence."""
    return full_sequence.find(cdr_seq)
