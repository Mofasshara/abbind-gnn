"""Active learning acquisition strategies for antibody design.

Implements acquisition functions that balance exploitation (selecting the
best predicted candidates) with exploration (selecting uncertain candidates
that might reveal new binding modes).

Available strategies:
    ucb         — Upper Confidence Bound: score + beta * uncertainty
    greedy      — Pure exploitation: rank by predicted score only
    thompson    — Thompson sampling: sample from posterior per candidate
    ei          — Expected Improvement over current best

The UCB strategy is Prescient-style: beta controls the explore/exploit tradeoff.
Higher beta → more exploration of uncertain regions of sequence space.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from loguru import logger

from abbind_gnn.types import DesignCandidate, PredictionResult


AcquisitionStrategy = Literal["ucb", "greedy", "thompson", "ei"]


class ActiveLearningSelector:
    """Select candidates for experimental evaluation using active learning.

    Args:
        strategy: Acquisition function strategy.
        beta: UCB exploration weight (ignored for greedy/thompson).
        budget_per_round: Number of candidates to select per iteration.
        total_budget: Maximum total experimental evaluations across all rounds.
        diversity_bonus: Bonus weight for penalising near-duplicate selections.
        diversity_radius: Edit distance below which two candidates are "too similar".
    """

    def __init__(
        self,
        strategy: AcquisitionStrategy = "ucb",
        beta: float = 2.0,
        budget_per_round: int = 10,
        total_budget: int = 100,
        diversity_bonus: float = 0.1,
        diversity_radius: int = 3,
    ) -> None:
        self.strategy = strategy
        self.beta = beta
        self.budget_per_round = budget_per_round
        self.total_budget = total_budget
        self.diversity_bonus = diversity_bonus
        self.diversity_radius = diversity_radius
        self._total_spent = 0

        logger.info(
            f"ActiveLearningSelector: strategy={strategy}, beta={beta}, "
            f"budget_per_round={budget_per_round}"
        )

    @property
    def remaining_budget(self) -> int:
        return max(0, self.total_budget - self._total_spent)

    def select(
        self,
        candidates: list[DesignCandidate],
        best_observed_score: float = 0.0,
    ) -> list[DesignCandidate]:
        """Select candidates for experimental evaluation.

        Args:
            candidates: Pool of candidates with predictions set.
            best_observed_score: Best observed score so far (used for EI).

        Returns:
            Selected candidates (up to budget_per_round).
        """
        n_select = min(self.budget_per_round, self.remaining_budget, len(candidates))

        if n_select == 0:
            logger.warning("Budget exhausted — no candidates selected")
            return []

        # Compute acquisition scores
        acq_scores = self._compute_acquisition(candidates, best_observed_score)

        # Apply diversity penalty
        if self.diversity_bonus > 0:
            acq_scores = self._apply_diversity_penalty(candidates, acq_scores)

        # Select top-n by acquisition score
        ranked_indices = np.argsort(acq_scores)[::-1]
        selected_indices = ranked_indices[:n_select].tolist()

        selected = [candidates[i] for i in selected_indices]
        for c in selected:
            c.selected = True

        self._total_spent += len(selected)

        logger.info(
            f"Selected {len(selected)} candidates (strategy={self.strategy}, "
            f"spent={self._total_spent}/{self.total_budget})"
        )

        return selected

    def _compute_acquisition(
        self,
        candidates: list[DesignCandidate],
        best_observed: float,
    ) -> np.ndarray:
        """Compute per-candidate acquisition scores."""
        scores = np.array([
            c.prediction.binding_score if c.prediction else 0.5
            for c in candidates
        ])
        uncertainties = np.array([
            c.prediction.uncertainty if c.prediction else 0.5
            for c in candidates
        ])

        if self.strategy == "ucb":
            return scores + self.beta * uncertainties

        elif self.strategy == "greedy":
            return scores

        elif self.strategy == "thompson":
            # Sample from per-candidate Gaussian posterior
            return np.array([
                float(np.random.normal(s, u))
                for s, u in zip(scores, uncertainties)
            ])

        elif self.strategy == "ei":
            # Expected Improvement: E[max(f(x) - best, 0)]
            # Approximated as: (mu - best) * Phi(z) + sigma * phi(z)
            from scipy.stats import norm
            z = (scores - best_observed) / (uncertainties + 1e-8)
            ei = (scores - best_observed) * norm.cdf(z) + uncertainties * norm.pdf(z)
            return np.maximum(ei, 0.0)

        else:
            raise ValueError(f"Unknown acquisition strategy: {self.strategy}")

    def _apply_diversity_penalty(
        self,
        candidates: list[DesignCandidate],
        acq_scores: np.ndarray,
    ) -> np.ndarray:
        """Penalise candidates that are too similar to other high-scoring candidates.

        Uses a greedy sequential selection approach: after picking each candidate,
        penalise remaining candidates that are too similar to the selected one.
        """
        from abbind_gnn.scoring.objectives import levenshtein_distance

        n = len(candidates)
        adjusted = acq_scores.copy()
        selected_seqs: list[str] = []

        for _ in range(min(self.budget_per_round, n)):
            # Find current best (with penalties applied)
            best_idx = int(np.argmax(adjusted))
            best_cdr = candidates[best_idx].antibody.cdr_regions.get("H3", "")
            selected_seqs.append(best_cdr)

            # Penalise similar candidates
            for j in range(n):
                cdr_j = candidates[j].antibody.cdr_regions.get("H3", "")
                for sel_cdr in selected_seqs:
                    if sel_cdr and cdr_j:
                        dist = levenshtein_distance(cdr_j, sel_cdr)
                        if dist < self.diversity_radius:
                            penalty = self.diversity_bonus * (1 - dist / self.diversity_radius)
                            adjusted[j] -= penalty

        return adjusted

    def update_beta(self, iteration: int, decay: float = 0.9) -> None:
        """Decay exploration weight over iterations (anneal toward greedy)."""
        self.beta = self.beta * (decay ** iteration)
        logger.debug(f"UCB beta updated: {self.beta:.3f} (iteration {iteration})")
