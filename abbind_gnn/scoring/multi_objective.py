"""Multi-objective scoring and Pareto front selection.

Combines all individual objectives into a unified score and provides
Pareto front computation for rigorous multi-objective optimisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger

from abbind_gnn.scoring.objectives import (
    binding_score,
    stability_score,
    diversity_score,
    developability_score,
)
from abbind_gnn.types import DesignCandidate, PredictionResult


@dataclass
class ObjectiveScores:
    """Individual and combined scores for one candidate."""
    binding: float
    stability: float
    diversity: float
    developability: float
    combined: float

    def to_dict(self) -> dict[str, float]:
        return {
            "binding": self.binding,
            "stability": self.stability,
            "diversity": self.diversity,
            "developability": self.developability,
            "combined": self.combined,
        }


DEFAULT_WEIGHTS = {
    "binding": 0.50,
    "stability": 0.20,
    "diversity": 0.15,
    "developability": 0.15,
}


class MultiObjectiveScorer:
    """Score candidates on multiple objectives and select via Pareto front.

    Args:
        weights: Dict of objective_name → weight. Should sum to ~1.
        use_pareto: Whether to use Pareto front selection (True) or
                    weighted sum ranking (False).
    """

    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
        use_pareto: bool = True,
    ) -> None:
        self.weights = weights or DEFAULT_WEIGHTS
        self.use_pareto = use_pareto

        # Normalise weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}

    def score_candidate(
        self,
        candidate: DesignCandidate,
        pool_cdr_sequences: Optional[list[str]] = None,
    ) -> ObjectiveScores:
        """Compute all objective scores for a single candidate.

        Args:
            candidate: DesignCandidate with prediction already populated.
            pool_cdr_sequences: CDR-H3 sequences of other candidates in pool
                                (used for diversity calculation).

        Returns:
            ObjectiveScores with all individual and combined scores.
        """
        pred = candidate.prediction
        ab = candidate.antibody

        # 1. Binding
        b_score = binding_score(
            predicted_score=pred.binding_score if pred else 0.5,
            uncertainty=pred.uncertainty if pred else 0.5,
        )

        # 2. Stability (use full antibody sequence)
        s_score = stability_score(ab.sequence)

        # 3. Diversity (compare CDR-H3 to pool)
        cdr_h3 = ab.cdr_regions.get("H3", ab.sequence[:20])
        d_score = diversity_score(cdr_h3, pool_cdr_sequences or [])

        # 4. Developability
        dev_score = developability_score(ab.sequence, cdr_h3=cdr_h3)

        # Combined weighted sum
        combined = (
            self.weights.get("binding", 0.5) * b_score
            + self.weights.get("stability", 0.2) * s_score
            + self.weights.get("diversity", 0.15) * d_score
            + self.weights.get("developability", 0.15) * dev_score
        )

        return ObjectiveScores(
            binding=b_score,
            stability=s_score,
            diversity=d_score,
            developability=dev_score,
            combined=float(combined),
        )

    def score_population(
        self,
        candidates: list[DesignCandidate],
        update_candidate_scores: bool = True,
    ) -> list[ObjectiveScores]:
        """Score an entire population with diversity computed relative to the pool.

        Args:
            candidates: List of DesignCandidate objects (predictions must be set).
            update_candidate_scores: If True, update candidate.multi_objective_score.

        Returns:
            List of ObjectiveScores, aligned with candidates.
        """
        # Extract CDR-H3 sequences for pool-relative diversity
        pool_h3s = [
            c.antibody.cdr_regions.get("H3", c.antibody.sequence[:20])
            for c in candidates
        ]

        all_scores: list[ObjectiveScores] = []
        for i, candidate in enumerate(candidates):
            # Diversity: compare against all others (exclude self)
            other_h3s = pool_h3s[:i] + pool_h3s[i + 1:]
            obj = self.score_candidate(candidate, pool_cdr_sequences=other_h3s)
            all_scores.append(obj)

            if update_candidate_scores:
                candidate.multi_objective_score = obj.combined

        return all_scores

    def select_top_k(
        self,
        candidates: list[DesignCandidate],
        scores: list[ObjectiveScores],
        k: int,
    ) -> list[DesignCandidate]:
        """Select top-k candidates by combined score or Pareto front.

        If use_pareto=True, first selects the Pareto front, then fills
        remaining slots with best combined scores.

        Args:
            candidates: Full candidate pool.
            scores: Corresponding ObjectiveScores.
            k: Number of candidates to select.

        Returns:
            Selected candidates (up to k).
        """
        if self.use_pareto:
            pareto_idx = compute_pareto_front(scores)
            pareto_candidates = [candidates[i] for i in pareto_idx]
            pareto_scores = [scores[i] for i in pareto_idx]

            logger.info(f"Pareto front: {len(pareto_idx)} candidates (selecting top {k})")

            # Sort Pareto front by combined score, fill remaining from full pool
            pareto_ranked = sorted(
                zip(pareto_candidates, pareto_scores),
                key=lambda x: x[1].combined,
                reverse=True,
            )

            selected = [c for c, _ in pareto_ranked[:k]]

            # If Pareto front smaller than k, fill with best non-Pareto
            if len(selected) < k:
                non_pareto = [
                    (candidates[i], scores[i])
                    for i in range(len(candidates))
                    if i not in pareto_idx
                ]
                non_pareto_ranked = sorted(non_pareto, key=lambda x: x[1].combined, reverse=True)
                selected += [c for c, _ in non_pareto_ranked[: k - len(selected)]]
        else:
            # Simple weighted sum ranking
            ranked = sorted(
                zip(candidates, scores),
                key=lambda x: x[1].combined,
                reverse=True,
            )
            selected = [c for c, _ in ranked[:k]]

        for c in selected:
            c.selected = True

        return selected


def compute_pareto_front(scores: list[ObjectiveScores]) -> list[int]:
    """Compute indices of non-dominated (Pareto optimal) candidates.

    A candidate is non-dominated if no other candidate is strictly better
    on all objectives simultaneously.

    Args:
        scores: List of ObjectiveScores.

    Returns:
        List of indices into scores that are on the Pareto front.
    """
    n = len(scores)
    if n == 0:
        return []

    # Build objective matrix (higher = better for all objectives)
    obj_matrix = np.array([
        [s.binding, s.stability, s.diversity, s.developability]
        for s in scores
    ])  # (n, 4)

    pareto_indices = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j is >= i on all objectives and > i on at least one
            if np.all(obj_matrix[j] >= obj_matrix[i]) and np.any(obj_matrix[j] > obj_matrix[i]):
                dominated = True
                break
        if not dominated:
            pareto_indices.append(i)

    return pareto_indices
