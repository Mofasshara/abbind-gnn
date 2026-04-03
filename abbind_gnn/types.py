"""Shared types and dataclasses used across the platform."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class AntibodySequence:
    """Represents a single antibody sequence with CDR annotations."""
    sequence: str
    name: str = "antibody"
    heavy_chain: Optional[str] = None
    light_chain: Optional[str] = None
    cdr_regions: dict[str, str] = field(default_factory=dict)
    # e.g. {"H1": "GFTFSSYA", "H2": "ISGSGGST", "H3": "ARDNYGYYY", ...}
    version: int = 0
    parent_name: Optional[str] = None
    mutations: list[str] = field(default_factory=list)  # e.g. ["H52A→G", "H99V→F"]


@dataclass
class AntigenSequence:
    """Represents an antigen sequence (target)."""
    sequence: str
    name: str = "antigen"
    pdb_id: Optional[str] = None
    chain_id: str = "A"


@dataclass
class BindingComplex:
    """Antibody–antigen complex with optional structure path."""
    antibody: AntibodySequence
    antigen: AntigenSequence
    pdb_path: Optional[str] = None
    ddg: Optional[float] = None      # experimental ΔΔG (kcal/mol), if known
    kd: Optional[float] = None       # experimental Kd (M), if known


@dataclass
class PredictionResult:
    """Output of the GNN binding predictor."""
    sequence_name: str
    binding_score: float             # normalized 0–1 (higher = better)
    uncertainty: float               # from MC Dropout
    attention_weights: Optional[np.ndarray] = None   # per-residue attention
    interface_residues: Optional[list[int]] = None


@dataclass
class DesignCandidate:
    """A single candidate from the design loop."""
    antibody: AntibodySequence
    prediction: Optional[PredictionResult] = None
    multi_objective_score: float = 0.0
    observed_score: Optional[float] = None   # lab simulator output
    iteration: int = 0
    selected: bool = False


@dataclass
class DesignHistory:
    """Full history of one design run."""
    run_id: str
    antigen: AntigenSequence
    iterations: list[list[DesignCandidate]] = field(default_factory=list)
    best_candidates: list[DesignCandidate] = field(default_factory=list)
    config: dict = field(default_factory=dict)
