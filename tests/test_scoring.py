"""Tests for scoring objectives and multi-objective scorer."""

import numpy as np
import pytest

from abbind_gnn.scoring.objectives import (
    binding_score, stability_score, diversity_score,
    developability_score, levenshtein_distance,
)
from abbind_gnn.scoring.multi_objective import (
    MultiObjectiveScorer, compute_pareto_front, ObjectiveScores,
)
from abbind_gnn.types import AntibodySequence, DesignCandidate, PredictionResult


# ─────────────────────────────────────────────────────────────────────────────
# Individual objectives
# ─────────────────────────────────────────────────────────────────────────────

def test_binding_score_range():
    for pred in [0.0, 0.25, 0.5, 0.75, 1.0]:
        score = binding_score(pred)
        assert 0.0 <= score <= 1.0, f"binding_score({pred}) = {score} out of range"


def test_binding_score_uncertainty_penalty():
    """Higher uncertainty should slightly reduce score."""
    s_certain = binding_score(0.8, uncertainty=0.01)
    s_uncertain = binding_score(0.8, uncertainty=0.5)
    assert s_certain >= s_uncertain


def test_stability_score_range():
    seqs = ["AEVQLVES", "MKTIIALSYIFCLVFA", "PPPPPPPP", ""]
    for seq in seqs:
        s = stability_score(seq)
        assert 0.0 <= s <= 1.0, f"stability_score returned {s} for '{seq}'"


def test_stability_proline_penalty():
    """Sequence with many prolines should have lower stability score."""
    s_normal = stability_score("EVQLVESGGGLVQPGG")
    s_prolines = stability_score("PPPPPPPPPPPPPPPP")
    assert s_normal > s_prolines


def test_levenshtein_distance():
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("ABC", "ABC") == 0
    assert levenshtein_distance("ABC", "ABD") == 1
    assert levenshtein_distance("ABC", "XYZ") == 3
    assert levenshtein_distance("KITTEN", "SITTING") == 3


def test_diversity_score_identical():
    """Identical sequence to pool → diversity = 0."""
    score = diversity_score("ARDNY", ["ARDNY", "GTTFG"])
    assert score == 0.0


def test_diversity_score_empty_pool():
    """Empty pool → maximum diversity."""
    score = diversity_score("ARDNY", [])
    assert score == 1.0


def test_developability_score_range():
    seqs = ["EVQLVESGGGLVQPGG" * 5, "CCCCCCCC", "MKTIIALSYIFCLVFAQASIM"]
    for seq in seqs:
        s = developability_score(seq)
        assert 0.0 <= s <= 1.0


def test_developability_excess_cysteine():
    """Too many cysteines should reduce developability."""
    s_normal = developability_score("EVQLVESGGGLVQPGG")
    s_cysteine = developability_score("CCCCCCCCCCCCCCC" + "EVQLVES")
    assert s_normal > s_cysteine


# ─────────────────────────────────────────────────────────────────────────────
# Pareto front
# ─────────────────────────────────────────────────────────────────────────────

def test_pareto_front_simple():
    """Point (1, 1, 1, 1) should dominate (0.5, 0.5, 0.5, 0.5)."""
    scores = [
        ObjectiveScores(binding=1.0, stability=1.0, diversity=1.0, developability=1.0, combined=1.0),
        ObjectiveScores(binding=0.5, stability=0.5, diversity=0.5, developability=0.5, combined=0.5),
    ]
    front = compute_pareto_front(scores)
    assert 0 in front
    assert 1 not in front


def test_pareto_front_non_dominated():
    """Two incomparable points should both be on the Pareto front."""
    scores = [
        ObjectiveScores(binding=0.9, stability=0.3, diversity=0.5, developability=0.5, combined=0.6),
        ObjectiveScores(binding=0.3, stability=0.9, diversity=0.5, developability=0.5, combined=0.6),
    ]
    front = compute_pareto_front(scores)
    assert 0 in front and 1 in front


def test_pareto_front_empty():
    assert compute_pareto_front([]) == []


# ─────────────────────────────────────────────────────────────────────────────
# Multi-objective scorer
# ─────────────────────────────────────────────────────────────────────────────

def _make_candidate(name: str, predicted: float = 0.7, uncertainty: float = 0.05) -> DesignCandidate:
    ab = AntibodySequence(
        sequence="EVQLVESGGGLVQPGGSLRLSCAAS",
        name=name,
        cdr_regions={"H3": "ARDNY", "H1": "GFTFS", "H2": "ISGS", "L1": "QSI", "L2": "AS", "L3": "QQS"},
    )
    pred = PredictionResult(
        sequence_name=name,
        binding_score=predicted,
        uncertainty=uncertainty,
    )
    return DesignCandidate(antibody=ab, prediction=pred)


def test_scorer_score_population():
    scorer = MultiObjectiveScorer()
    candidates = [_make_candidate(f"ab{i}", predicted=0.5 + i * 0.1) for i in range(5)]
    scores = scorer.score_population(candidates)
    assert len(scores) == 5
    for s in scores:
        assert 0.0 <= s.combined <= 1.0


def test_scorer_weights_normalised():
    """Weights should be auto-normalised to sum to 1."""
    scorer = MultiObjectiveScorer(weights={"binding": 2.0, "stability": 1.0, "diversity": 1.0, "developability": 0.0})
    assert abs(sum(scorer.weights.values()) - 1.0) < 1e-6


def test_scorer_select_top_k():
    scorer = MultiObjectiveScorer(use_pareto=False)  # weighted sum for determinism
    candidates = [_make_candidate(f"ab{i}", predicted=float(i) / 10) for i in range(10)]
    scores = scorer.score_population(candidates)
    selected = scorer.select_top_k(candidates, scores, k=3)
    assert len(selected) <= 3
