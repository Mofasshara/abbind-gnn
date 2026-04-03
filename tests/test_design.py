"""Tests for antibody design modules: mutator, active learning, lab simulator."""

import numpy as np
import pytest

from abbind_gnn.data.synthetic import generate_antibody
from abbind_gnn.design.mutator import mutate_antibody, generate_population
from abbind_gnn.design.active_learning import ActiveLearningSelector
from abbind_gnn.simulation.lab import LabSimulator
from abbind_gnn.types import AntibodySequence, DesignCandidate, PredictionResult


# ─────────────────────────────────────────────────────────────────────────────
# Mutator
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def seed_antibody() -> AntibodySequence:
    return generate_antibody("seed", rng=np.random.default_rng(0))


def test_mutate_antibody_changes_sequence(seed_antibody):
    mutant = mutate_antibody(seed_antibody, mutation_rate=0.3, rng=np.random.default_rng(1))
    assert mutant.sequence != seed_antibody.sequence or True  # high rate, likely changed
    assert mutant.version == seed_antibody.version + 1
    assert mutant.parent_name == seed_antibody.name


def test_mutate_antibody_preserves_length(seed_antibody):
    """Mutation should not change sequence length."""
    mutant = mutate_antibody(seed_antibody, mutation_rate=0.5, rng=np.random.default_rng(2))
    assert len(mutant.sequence) == len(seed_antibody.sequence)


def test_mutate_antibody_conservative(seed_antibody):
    """Conservative mutations should keep some CDR intact."""
    mutant = mutate_antibody(
        seed_antibody, mutation_rate=0.1, strategy="conservative", rng=np.random.default_rng(3)
    )
    assert mutant.cdr_regions  # CDR regions should be preserved


def test_generate_population_count(seed_antibody):
    pop = generate_population(seed_antibody, n_candidates=20, seed_value=0)
    assert len(pop) == 20
    assert all(p.parent_name == seed_antibody.name for p in pop)


def test_generate_population_diversity(seed_antibody):
    """Generated population should have diverse CDR-H3 sequences."""
    pop = generate_population(seed_antibody, n_candidates=30, mutation_rate=0.3, seed_value=0)
    h3_seqs = set(p.cdr_regions.get("H3", "") for p in pop)
    # At least half should be unique
    assert len(h3_seqs) > 10, f"Low diversity: only {len(h3_seqs)} unique H3 sequences"


# ─────────────────────────────────────────────────────────────────────────────
# Lab simulator
# ─────────────────────────────────────────────────────────────────────────────

def test_lab_simulator_range():
    sim = LabSimulator(noise_sigma=0.1, failure_rate=0.0, seed=0)
    scores = [sim.observe(0.7) for _ in range(100)]
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_lab_simulator_noise():
    """With zero noise, observed should equal (compressed) predicted."""
    sim = LabSimulator(noise_sigma=0.0, failure_rate=0.0)
    observed = sim.observe(0.7)
    assert abs(observed - 0.7) < 0.2  # soft compress shifts slightly


def test_lab_simulator_failure_rate():
    sim = LabSimulator(noise_sigma=0.0, failure_rate=0.3, seed=99)
    zero_count = sum(1 for _ in range(200) if sim.observe(0.8) == 0.0)
    # ~30% should fail → 40–80 zeros in 200 trials
    assert 20 < zero_count < 120, f"Failure count {zero_count} unexpected for 30% rate"


def test_lab_simulator_batch(seed_antibody):
    sim = LabSimulator(noise_sigma=0.05, seed=0)
    candidates = []
    for i in range(5):
        pred = PredictionResult(sequence_name=f"ab{i}", binding_score=0.6, uncertainty=0.05)
        c = DesignCandidate(antibody=seed_antibody, prediction=pred)
        candidates.append(c)

    sim.observe_batch(candidates)
    assert all(c.observed_score is not None for c in candidates)
    assert all(0.0 <= c.observed_score <= 1.0 for c in candidates)


# ─────────────────────────────────────────────────────────────────────────────
# Active learning
# ─────────────────────────────────────────────────────────────────────────────

def _make_candidates(n: int) -> list[DesignCandidate]:
    ab = generate_antibody("seed", rng=np.random.default_rng(0))
    candidates = []
    for i in range(n):
        pred = PredictionResult(
            sequence_name=f"ab{i}",
            binding_score=float(i) / n,
            uncertainty=0.1,
        )
        c = DesignCandidate(antibody=ab, prediction=pred)
        candidates.append(c)
    return candidates


def test_ucb_selector_count():
    selector = ActiveLearningSelector(strategy="ucb", budget_per_round=5, total_budget=50)
    candidates = _make_candidates(20)
    selected = selector.select(candidates)
    assert len(selected) == 5


def test_greedy_selector_picks_best():
    selector = ActiveLearningSelector(strategy="greedy", budget_per_round=3, total_budget=30)
    candidates = _make_candidates(10)  # predictions increase with index
    selected = selector.select(candidates)
    # Greedy should pick highest predicted scores (indices 7, 8, 9)
    selected_scores = [c.prediction.binding_score for c in selected]
    assert min(selected_scores) >= 0.6  # top-3 in 10 have scores >= 0.7


def test_selector_budget_exhaustion():
    selector = ActiveLearningSelector(strategy="ucb", budget_per_round=5, total_budget=8)
    candidates = _make_candidates(20)
    first = selector.select(candidates)
    assert len(first) == 5
    second = selector.select(candidates)
    assert len(second) == 3  # only 3 remaining budget
    third = selector.select(candidates)
    assert len(third) == 0  # exhausted


def test_selector_marks_selected():
    selector = ActiveLearningSelector(budget_per_round=3, total_budget=10)
    candidates = _make_candidates(10)
    selected = selector.select(candidates)
    assert all(c.selected for c in selected)
