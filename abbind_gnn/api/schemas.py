"""Pydantic schemas for the AbBind-GNN REST API."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Request schemas
# ─────────────────────────────────────────────────────────────────────────────

class DesignRequest(BaseModel):
    """POST /design request body."""
    antigen_sequence: str = Field(
        ..., description="Target antigen amino acid sequence"
    )
    antigen_name: str = Field(default="target_antigen")
    seed_antibody_sequence: Optional[str] = Field(
        default=None, description="Optional seed antibody sequence. Auto-generated if omitted."
    )
    iterations: int = Field(default=5, ge=1, le=20)
    candidates_per_iter: int = Field(default=50, ge=5, le=500)
    mutation_rate: float = Field(default=0.2, ge=0.01, le=1.0)
    focus_cdr: str = Field(default="H3", description="CDR region to focus mutations on")
    top_k: int = Field(default=10, ge=1, le=50)

    model_config = {"json_schema_extra": {
        "example": {
            "antigen_sequence": "MKTIIALSYIFCLVFA...",
            "antigen_name": "spike_protein_rbd",
            "iterations": 3,
            "candidates_per_iter": 20,
        }
    }}


class PredictRequest(BaseModel):
    """POST /predict request body."""
    antibody_sequence: str = Field(..., description="Antibody amino acid sequence")
    antigen_sequence: str = Field(..., description="Antigen amino acid sequence")
    antibody_name: str = Field(default="antibody")
    antigen_name: str = Field(default="antigen")
    return_attention: bool = Field(default=False)


# ─────────────────────────────────────────────────────────────────────────────
# Response schemas
# ─────────────────────────────────────────────────────────────────────────────

class CandidateResult(BaseModel):
    name: str
    cdr_h3: str
    predicted_score: float
    uncertainty: float
    observed_score: Optional[float]
    multi_objective_score: float
    mutations: list[str]
    iteration: int


class IterationSummary(BaseModel):
    iteration: int
    n_candidates: int
    n_selected: int
    best_predicted: float
    best_observed: Optional[float]


class DesignResponse(BaseModel):
    """POST /design response."""
    run_id: str
    status: str          # "completed" | "running" | "failed"
    best_sequences: list[CandidateResult]
    scores: list[float]
    history: list[IterationSummary]
    total_candidates_evaluated: int
    best_observed_score: float


class PredictResponse(BaseModel):
    """POST /predict response."""
    antibody_name: str
    binding_score: float
    uncertainty: float
    attention_weights: Optional[list[float]]
    interface_residues: Optional[list[int]]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    device: str


class RunStatusResponse(BaseModel):
    run_id: str
    status: str
    created_at: str
    result: Optional[DesignResponse]
