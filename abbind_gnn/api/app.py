"""AbBind-GNN FastAPI application.

Endpoints:
    GET  /health              — Liveness + model status
    POST /predict             — Single Ab–Ag binding prediction
    POST /design              — Full iterative design loop (async background task)
    GET  /runs                — List all design runs
    GET  /runs/{run_id}       — Get results for a specific run
    GET  /runs/{run_id}/best  — Get top candidates from a run
"""

from __future__ import annotations

import asyncio
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Optional

import torch
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

from abbind_gnn import __version__
from abbind_gnn.api.schemas import (
    DesignRequest, DesignResponse, PredictRequest, PredictResponse,
    HealthResponse, RunStatusResponse, CandidateResult, IterationSummary,
)
from abbind_gnn.config import load_config, get_device
from abbind_gnn.data.embeddings import get_embedder, get_esmfold
from abbind_gnn.data.synthetic import generate_antibody, generate_antigen
from abbind_gnn.design.loop import build_design_loop_from_config
from abbind_gnn.models.predictor import BindingPredictor
from abbind_gnn.types import AntibodySequence, AntigenSequence, DesignHistory


# ─────────────────────────────────────────────────────────────────────────────
# App initialisation
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AbBind-GNN v3",
    description="Prescient-style antibody design & binding prediction API",
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread pool for CPU-bound tasks (GNN inference, graph construction)
_executor = ThreadPoolExecutor(max_workers=2)

# In-memory run store (replace with Redis/DB for production)
_run_store: dict[str, dict] = {}
_predictor: Optional[BindingPredictor] = None


def get_predictor() -> BindingPredictor:
    """Lazy-load the binding predictor singleton."""
    global _predictor
    if _predictor is None:
        _predictor = BindingPredictor.from_config()
    return _predictor


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Liveness probe — returns model + device status."""
    cfg = load_config()
    device = get_device(cfg)

    model_loaded = _predictor is not None

    return HealthResponse(
        status="ok",
        version=__version__,
        model_loaded=model_loaded,
        device=device,
    )


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
async def predict(request: PredictRequest) -> PredictResponse:
    """Predict binding affinity for a single Ab–Ag pair.

    Returns binding score, uncertainty (MC Dropout), and optionally
    per-residue attention weights.
    """
    predictor = get_predictor()

    antibody = AntibodySequence(
        sequence=request.antibody_sequence,
        name=request.antibody_name,
        heavy_chain=request.antibody_sequence,  # treat as VH if no annotation
    )
    antigen = AntigenSequence(
        sequence=request.antigen_sequence,
        name=request.antigen_name,
    )

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        _executor,
        lambda: predictor.predict(antibody, antigen, return_attention=request.return_attention),
    )

    return PredictResponse(
        antibody_name=result.sequence_name,
        binding_score=result.binding_score,
        uncertainty=result.uncertainty,
        attention_weights=result.attention_weights.tolist() if result.attention_weights is not None else None,
        interface_residues=result.interface_residues,
    )


@app.post("/design", response_model=DesignResponse, tags=["design"])
async def design(request: DesignRequest, background_tasks: BackgroundTasks) -> DesignResponse:
    """Run iterative antibody design loop.

    Executes the full generate→predict→score→select→observe cycle for
    the specified number of iterations and returns the best candidates.
    """
    run_id = str(uuid.uuid4())[:8]
    _run_store[run_id] = {
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None,
    }

    antigen = AntigenSequence(
        sequence=request.antigen_sequence,
        name=request.antigen_name,
    )

    seed_antibody = None
    if request.seed_antibody_sequence:
        import numpy as np
        seed_antibody = AntibodySequence(
            sequence=request.seed_antibody_sequence,
            name="user_seed",
            heavy_chain=request.seed_antibody_sequence,
        )

    # Run synchronously for simplicity (background tasks for long runs)
    try:
        loop_runner = build_design_loop_from_config()
        loop_runner.n_iterations = request.iterations
        loop_runner.candidates_per_iter = request.candidates_per_iter
        loop_runner.mutation_rate = request.mutation_rate
        loop_runner.focus_cdr = request.focus_cdr
        loop_runner.top_k = request.top_k

        event_loop = asyncio.get_event_loop()
        history: DesignHistory = await event_loop.run_in_executor(
            _executor,
            lambda: loop_runner.run(antigen=antigen, seed_antibody=seed_antibody, run_id=run_id),
        )

        response = _history_to_response(history)
        _run_store[run_id]["status"] = "completed"
        _run_store[run_id]["result"] = response

        return response

    except Exception as e:
        _run_store[run_id]["status"] = "failed"
        logger.error(f"Design run {run_id} failed: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Design loop failed: {str(e)}")


@app.get("/runs", tags=["design"])
async def list_runs() -> list[dict]:
    """List all design runs with their status."""
    return [
        {
            "run_id": run_id,
            "status": info["status"],
            "created_at": info["created_at"],
        }
        for run_id, info in _run_store.items()
    ]


@app.get("/runs/{run_id}", response_model=RunStatusResponse, tags=["design"])
async def get_run(run_id: str) -> RunStatusResponse:
    """Get status and results for a specific design run."""
    if run_id not in _run_store:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    info = _run_store[run_id]
    return RunStatusResponse(
        run_id=run_id,
        status=info["status"],
        created_at=info["created_at"],
        result=info.get("result"),
    )


@app.get("/runs/{run_id}/best", tags=["design"])
async def get_best_candidates(run_id: str, top_k: int = 5) -> list[CandidateResult]:
    """Get top-k candidates from a completed design run."""
    if run_id not in _run_store:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    info = _run_store[run_id]
    if info["status"] != "completed" or info["result"] is None:
        raise HTTPException(status_code=400, detail=f"Run {run_id} is {info['status']}")

    return info["result"].best_sequences[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard route
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path as _Path
_DASHBOARD_DIR = _Path(__file__).parent.parent.parent / "dashboard"

if _DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_DASHBOARD_DIR / "static")), name="static")

    @app.get("/", include_in_schema=False)
    async def dashboard():
        index = _DASHBOARD_DIR / "templates" / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"message": "AbBind-GNN API", "docs": "/docs"}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _history_to_response(history: DesignHistory) -> DesignResponse:
    """Convert DesignHistory to API response schema."""
    best = []
    for c in history.best_candidates:
        best.append(CandidateResult(
            name=c.antibody.name,
            cdr_h3=c.antibody.cdr_regions.get("H3", ""),
            predicted_score=c.prediction.binding_score if c.prediction else 0.0,
            uncertainty=c.prediction.uncertainty if c.prediction else 1.0,
            observed_score=c.observed_score,
            multi_objective_score=c.multi_objective_score,
            mutations=c.antibody.mutations,
            iteration=c.iteration,
        ))

    iter_summaries = []
    for i, iter_list in enumerate(history.iterations):
        pred_scores = [c.prediction.binding_score for c in iter_list if c.prediction]
        obs_scores = [c.observed_score for c in iter_list if c.observed_score is not None]
        iter_summaries.append(IterationSummary(
            iteration=i,
            n_candidates=len(iter_list),
            n_selected=sum(1 for c in iter_list if c.selected),
            best_predicted=max(pred_scores, default=0.0),
            best_observed=max(obs_scores) if obs_scores else None,
        ))

    all_obs = [c.observed_score for c in history.best_candidates if c.observed_score is not None]

    return DesignResponse(
        run_id=history.run_id,
        status="completed",
        best_sequences=best,
        scores=[c.predicted_score for c in best],
        history=iter_summaries,
        total_candidates_evaluated=sum(
            sum(1 for c in il if c.observed_score is not None)
            for il in history.iterations
        ),
        best_observed_score=max(all_obs, default=0.0),
    )


def main() -> None:
    """CLI entry point for starting the API server."""
    import uvicorn
    cfg = load_config()
    uvicorn.run(
        "abbind_gnn.api.app:app",
        host=cfg.api.host,
        port=cfg.api.port,
        reload=cfg.api.reload,
        log_level=cfg.api.log_level,
        workers=cfg.api.workers,
    )


if __name__ == "__main__":
    main()
