"""Iterative antibody design loop — the Prescient-style core.

Orchestrates the full design cycle:
    1. Generate: mutate seed antibody → candidate pool
    2. Predict: GNN binding prediction + uncertainty for each candidate
    3. Score: multi-objective scoring (binding, stability, diversity, developability)
    4. Select: active learning (UCB) to choose candidates for lab evaluation
    5. Observe: lab simulator provides stochastic experimental feedback
    6. Update: use best observed candidates as seeds for next iteration

This loop runs for N iterations, maintaining a history of all candidates,
scores, mutations, and decisions for full reproducibility.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Optional

from loguru import logger

from abbind_gnn.config import load_config, get_device
from abbind_gnn.data.embeddings import get_embedder, get_esmfold
from abbind_gnn.data.synthetic import generate_antibody, generate_antigen
from abbind_gnn.design.active_learning import ActiveLearningSelector
from abbind_gnn.design.mutator import generate_population
from abbind_gnn.models.factory import build_model
from abbind_gnn.models.predictor import BindingPredictor
from abbind_gnn.scoring.multi_objective import MultiObjectiveScorer
from abbind_gnn.simulation.lab import LabSimulator
from abbind_gnn.types import (
    AntibodySequence, AntigenSequence,
    DesignCandidate, DesignHistory, PredictionResult
)


class DesignLoop:
    """Iterative antibody design loop.

    Args:
        predictor: BindingPredictor (GNN model wrapper).
        scorer: MultiObjectiveScorer.
        simulator: LabSimulator.
        selector: ActiveLearningSelector.
        n_iterations: Number of design iterations.
        candidates_per_iter: Candidates generated per iteration.
        top_k: Best candidates to keep between iterations.
        mutation_rate: Per-CDR mutation rate.
        focus_cdr: CDR to focus mutations on.
        log_dir: Directory to save run history JSON.
    """

    def __init__(
        self,
        predictor: BindingPredictor,
        scorer: MultiObjectiveScorer,
        simulator: LabSimulator,
        selector: ActiveLearningSelector,
        n_iterations: int = 5,
        candidates_per_iter: int = 50,
        top_k: int = 10,
        mutation_rate: float = 0.2,
        focus_cdr: str = "H3",
        log_dir: Optional[Path] = None,
    ) -> None:
        self.predictor = predictor
        self.scorer = scorer
        self.simulator = simulator
        self.selector = selector
        self.n_iterations = n_iterations
        self.candidates_per_iter = candidates_per_iter
        self.top_k = top_k
        self.mutation_rate = mutation_rate
        self.focus_cdr = focus_cdr
        self.log_dir = log_dir or Path("logs/design_runs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        antigen: AntigenSequence,
        seed_antibody: Optional[AntibodySequence] = None,
        run_id: Optional[str] = None,
    ) -> DesignHistory:
        """Run the full iterative design loop.

        Args:
            antigen: Target antigen sequence.
            seed_antibody: Starting antibody. Auto-generated if None.
            run_id: Unique run identifier. Auto-generated if None.

        Returns:
            DesignHistory with full per-iteration records.
        """
        run_id = run_id or str(uuid.uuid4())[:8]
        logger.info(f"Starting design run {run_id} | iterations={self.n_iterations}")

        # Seed antibody
        if seed_antibody is None:
            import numpy as np
            seed_antibody = generate_antibody("seed_ab", rng=np.random.default_rng(42))
            logger.info(f"Auto-generated seed antibody: {seed_antibody.name}")

        history = DesignHistory(
            run_id=run_id,
            antigen=antigen,
            iterations=[],
            best_candidates=[],
        )

        # Track best observed score for EI acquisition
        best_observed = 0.0
        # Track seeds across iterations (start from seed + any top-k survivors)
        current_seeds = [seed_antibody]

        for iteration in range(self.n_iterations):
            logger.info(f"═══ Iteration {iteration + 1}/{self.n_iterations} ═══")

            iter_candidates: list[DesignCandidate] = []

            # ── 1. GENERATE ────────────────────────────────────────────────────
            n_per_seed = max(1, self.candidates_per_iter // len(current_seeds))
            for seed in current_seeds:
                population = generate_population(
                    seed=seed,
                    n_candidates=n_per_seed,
                    mutation_rate=self.mutation_rate,
                    strategy="random",
                    focus_cdr=self.focus_cdr,
                    seed_value=iteration * 1000,
                )
                for ab in population:
                    iter_candidates.append(DesignCandidate(antibody=ab, iteration=iteration))

            logger.info(f"Generated {len(iter_candidates)} candidates")

            # ── 2. PREDICT ─────────────────────────────────────────────────────
            logger.info("Running GNN predictions...")
            predictions = self.predictor.predict_batch(
                [c.antibody for c in iter_candidates],
                antigen=antigen,
            )
            for candidate, pred in zip(iter_candidates, predictions):
                candidate.prediction = pred

            # ── 3. SCORE ───────────────────────────────────────────────────────
            logger.info("Computing multi-objective scores...")
            scores = self.scorer.score_population(iter_candidates, update_candidate_scores=True)

            # ── 4. SELECT (Active Learning) ────────────────────────────────────
            logger.info("Active learning selection...")
            selected = self.selector.select(
                candidates=iter_candidates,
                best_observed_score=best_observed,
            )
            logger.info(f"Selected {len(selected)} candidates for lab evaluation")

            # ── 5. OBSERVE (Lab Simulation) ────────────────────────────────────
            logger.info("Simulating lab observations...")
            selected = self.simulator.observe_batch(selected)

            # Update best observed score
            for c in selected:
                if c.observed_score is not None and c.observed_score > best_observed:
                    best_observed = c.observed_score

            # Log iteration stats
            obs_scores = [c.observed_score for c in selected if c.observed_score is not None]
            pred_scores = [c.prediction.binding_score for c in iter_candidates if c.prediction]
            logger.info(
                f"Iteration {iteration + 1} summary:\n"
                f"  Generated:      {len(iter_candidates)} candidates\n"
                f"  Predicted mean: {sum(pred_scores)/len(pred_scores):.3f}\n"
                f"  Selected:       {len(selected)}\n"
                f"  Observed mean:  {sum(obs_scores)/max(len(obs_scores),1):.3f}\n"
                f"  Best observed:  {best_observed:.3f}"
            )

            # Record iteration
            history.iterations.append(iter_candidates)

            # ── 6. UPDATE seeds for next iteration ─────────────────────────────
            # Sort selected by observed score + predicted score combined
            selected_ranked = sorted(
                selected,
                key=lambda c: (
                    (c.observed_score or 0.0) * 0.6
                    + c.multi_objective_score * 0.4
                ),
                reverse=True,
            )
            current_seeds = [c.antibody for c in selected_ranked[: self.top_k]]
            logger.info(f"Updated seeds: {len(current_seeds)} candidates carrying to next iteration")

            # Decay UCB beta (less exploration as we converge)
            self.selector.update_beta(iteration)

        # ── Final best candidates ───────────────────────────────────────────────
        all_candidates = [c for iter_list in history.iterations for c in iter_list]
        observed = [c for c in all_candidates if c.observed_score is not None]
        history.best_candidates = sorted(
            observed, key=lambda c: c.observed_score or 0.0, reverse=True
        )[: self.top_k]

        logger.success(
            f"Design run {run_id} complete!\n"
            f"  Total candidates evaluated: {len(observed)}\n"
            f"  Best observed score: {best_observed:.4f}\n"
            f"  Best candidate: {history.best_candidates[0].antibody.name if history.best_candidates else 'N/A'}"
        )

        # Save history
        self._save_history(history)
        return history

    def _save_history(self, history: DesignHistory) -> None:
        """Serialise design history to JSON."""
        path = self.log_dir / f"run_{history.run_id}.json"

        def serialize_candidate(c: DesignCandidate) -> dict:
            return {
                "name": c.antibody.name,
                "sequence": c.antibody.sequence[:50] + "...",  # truncate for readability
                "cdr_H3": c.antibody.cdr_regions.get("H3", ""),
                "mutations": c.antibody.mutations,
                "version": c.antibody.version,
                "parent": c.antibody.parent_name,
                "iteration": c.iteration,
                "predicted_score": c.prediction.binding_score if c.prediction else None,
                "uncertainty": c.prediction.uncertainty if c.prediction else None,
                "multi_objective_score": c.multi_objective_score,
                "observed_score": c.observed_score,
                "selected": c.selected,
            }

        payload = {
            "run_id": history.run_id,
            "antigen_name": history.antigen.name,
            "n_iterations": len(history.iterations),
            "best_candidates": [serialize_candidate(c) for c in history.best_candidates],
            "iteration_summaries": [
                {
                    "iteration": i,
                    "n_candidates": len(iter_list),
                    "n_selected": sum(1 for c in iter_list if c.selected),
                    "best_predicted": max(
                        (c.prediction.binding_score for c in iter_list if c.prediction), default=0.0
                    ),
                    "best_observed": max(
                        (c.observed_score for c in iter_list if c.observed_score is not None), default=None
                    ),
                }
                for i, iter_list in enumerate(history.iterations)
            ],
        }

        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"History saved → {path}")


def build_design_loop_from_config(
    config_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
) -> DesignLoop:
    """Factory: build a DesignLoop from config file."""
    cfg = load_config(config_path)

    # Predictor
    predictor = BindingPredictor.from_config(config_path, checkpoint_path)

    # Scorer
    scorer = MultiObjectiveScorer(
        weights=dict(cfg.scoring.weights),
        use_pareto=cfg.scoring.pareto_front,
    )

    # Lab simulator
    simulator = LabSimulator(
        noise_sigma=cfg.simulator.noise_sigma,
        systematic_bias=cfg.simulator.systematic_bias,
        failure_rate=cfg.simulator.failure_rate,
        seed=cfg.simulator.seed,
    )

    # Active learning
    selector = ActiveLearningSelector(
        strategy=cfg.active_learning.strategy,
        beta=cfg.active_learning.beta,
        budget_per_round=cfg.active_learning.budget_per_round,
        total_budget=cfg.active_learning.total_budget,
        diversity_bonus=cfg.active_learning.diversity_bonus,
    )

    return DesignLoop(
        predictor=predictor,
        scorer=scorer,
        simulator=simulator,
        selector=selector,
        n_iterations=cfg.design.iterations,
        candidates_per_iter=cfg.design.candidates_per_iter,
        top_k=cfg.design.top_k,
        mutation_rate=cfg.design.mutation_rate,
        focus_cdr=cfg.design.focus_cdr,
    )


def main() -> None:
    """CLI entry point for running a design loop."""
    import argparse
    import numpy as np

    parser = argparse.ArgumentParser(description="Run AbBind-GNN design loop")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--checkpoint", default=None, help="Path to model checkpoint")
    parser.add_argument("--antigen-seq", default=None, help="Antigen amino acid sequence")
    parser.add_argument("--antigen-name", default="target_antigen")
    parser.add_argument("--seed-antibody", default=None, help="Seed antibody sequence")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    loop = build_design_loop_from_config(args.config, args.checkpoint)

    antigen_seq = args.antigen_seq or generate_antigen("target", length=100).sequence
    antigen = AntigenSequence(sequence=antigen_seq, name=args.antigen_name)

    if args.iterations:
        loop.n_iterations = args.iterations

    history = loop.run(antigen=antigen, run_id=args.run_id)

    print(f"\nTop candidates:")
    for i, c in enumerate(history.best_candidates[:5]):
        print(
            f"  {i+1}. {c.antibody.name} | "
            f"observed={c.observed_score:.3f} | "
            f"predicted={c.prediction.binding_score:.3f} | "
            f"H3={c.antibody.cdr_regions.get('H3', 'N/A')}"
        )


if __name__ == "__main__":
    main()
