"""Lab-in-the-loop simulator.

Simulates wet lab experimental feedback on antibody candidates by adding
realistic stochastic noise to the model's predicted binding scores.

This represents the fundamental challenge in drug discovery: the model's
prediction diverges from experimental reality due to:
  1. Gaussian noise (assay variability, measurement error)
  2. Systematic bias (consistent model errors for certain sequence classes)
  3. Catastrophic failures (aggregation, expression issues, etc.)
  4. Non-linear effects (cooperative binding, conformational changes)

The simulator is designed to be modular — a real lab assay result can
be substituted as a drop-in replacement for the stochastic model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger

from abbind_gnn.types import DesignCandidate


class LabSimulator:
    """Stochastic lab feedback simulator.

    Models the gap between predicted and observed binding affinity as:
        observed = f(predicted) + noise + bias + catastrophic_failure

    Where:
        f(predicted) — optional nonlinear transform (default: identity)
        noise ~ N(0, sigma^2) — assay variability
        bias — systematic model error (constant offset)
        catastrophic_failure — with probability failure_rate, score collapses to 0

    Args:
        noise_sigma: Std dev of Gaussian noise (in score units, 0–1 scale).
        systematic_bias: Constant score offset (positive = model overestimates).
        failure_rate: Probability of catastrophic failure (score → 0).
        nonlinear: If True, applies a slight S-curve to compress extreme predictions.
        seed: RNG seed for reproducibility.
    """

    def __init__(
        self,
        noise_sigma: float = 0.05,
        systematic_bias: float = 0.0,
        failure_rate: float = 0.05,
        nonlinear: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.noise_sigma = noise_sigma
        self.systematic_bias = systematic_bias
        self.failure_rate = failure_rate
        self.nonlinear = nonlinear
        self.rng = np.random.default_rng(seed)
        self._n_calls = 0
        self._n_failures = 0

        logger.info(
            f"LabSimulator initialized: sigma={noise_sigma}, bias={systematic_bias}, "
            f"failure_rate={failure_rate}"
        )

    def observe(self, predicted_score: float) -> float:
        """Simulate a single experimental observation.

        Args:
            predicted_score: Model's predicted binding score [0, 1].

        Returns:
            Simulated observed score [0, 1].
        """
        self._n_calls += 1

        # Catastrophic failure (expression failure, aggregation, etc.)
        if self.rng.random() < self.failure_rate:
            self._n_failures += 1
            logger.debug(f"Lab failure for candidate {self._n_calls} (catastrophic failure)")
            return 0.0

        # Optional nonlinear transform: compress predictions toward 0.5
        # (models tend to be overconfident at extremes)
        score = predicted_score
        if self.nonlinear:
            score = _soft_compress(score)

        # Systematic bias
        score = score - self.systematic_bias

        # Gaussian noise
        noise = self.rng.normal(0.0, self.noise_sigma)
        score = score + noise

        return float(np.clip(score, 0.0, 1.0))

    def observe_batch(self, candidates: list[DesignCandidate]) -> list[DesignCandidate]:
        """Apply simulated lab observations to a batch of candidates.

        Mutates candidates in-place by setting candidate.observed_score.

        Args:
            candidates: Candidates with prediction.binding_score populated.

        Returns:
            Same candidates with observed_score set.
        """
        for candidate in candidates:
            if candidate.prediction is None:
                logger.warning(f"No prediction for {candidate.antibody.name} — skipping lab sim")
                continue

            observed = self.observe(candidate.prediction.binding_score)
            candidate.observed_score = observed

        return candidates

    @property
    def failure_statistics(self) -> dict:
        return {
            "total_observations": self._n_calls,
            "total_failures": self._n_failures,
            "failure_rate_observed": self._n_failures / max(self._n_calls, 1),
        }

    def reset_stats(self) -> None:
        self._n_calls = 0
        self._n_failures = 0


def _soft_compress(x: float, k: float = 0.8) -> float:
    """Softly compress a score toward 0.5 to model overconfidence.

    f(x) = 0.5 + k * (x - 0.5)
    For k=0.8: maps [0,1] → [0.1, 0.9]
    """
    return 0.5 + k * (x - 0.5)
