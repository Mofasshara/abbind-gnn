"""High-level binding predictor — wraps the GNN model and graph pipeline.

This is the single interface used by the design loop, API, and notebooks
to go from AntibodySequence + AntigenSequence → PredictionResult.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from loguru import logger

from abbind_gnn.config import load_config, get_device
from abbind_gnn.data.embeddings import ESM2Embedder, ESMFoldClient, get_embedder, get_esmfold
from abbind_gnn.graph.pipeline import build_complex_graph
from abbind_gnn.models.gnn import AbBindGNN
from abbind_gnn.models.factory import build_model, load_checkpoint
from abbind_gnn.types import AntibodySequence, AntigenSequence, PredictionResult
from abbind_gnn.exceptions import ModelNotFoundError


class BindingPredictor:
    """End-to-end binding affinity predictor.

    Usage:
        predictor = BindingPredictor.from_config()
        result = predictor.predict(antibody, antigen)
        results = predictor.predict_batch(antibodies, antigen)
    """

    def __init__(
        self,
        model: AbBindGNN,
        embedder: ESM2Embedder,
        esmfold: ESMFoldClient,
        device: torch.device,
        mc_dropout_samples: int = 20,
        distance_threshold: float = 8.0,
    ) -> None:
        self.model = model.to(device).eval()
        self.embedder = embedder
        self.esmfold = esmfold
        self.device = device
        self.mc_dropout_samples = mc_dropout_samples
        self.distance_threshold = distance_threshold

    @classmethod
    def from_config(
        cls,
        config_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
    ) -> "BindingPredictor":
        """Factory method — build predictor from config + optional checkpoint."""
        cfg = load_config(config_path)
        device = torch.device(get_device(cfg))

        embedder = get_embedder(model_name=cfg.embeddings.esm_model)
        esmfold = get_esmfold()

        if checkpoint_path:
            model = load_checkpoint(cfg, checkpoint_path, device=device)
        else:
            logger.warning("No checkpoint provided — using random weights. Train the model first.")
            model = build_model(cfg).to(device)

        return cls(
            model=model,
            embedder=embedder,
            esmfold=esmfold,
            device=device,
            mc_dropout_samples=cfg.model.mc_dropout_samples,
            distance_threshold=cfg.graph.distance_threshold,
        )

    def predict(
        self,
        antibody: AntibodySequence,
        antigen: AntigenSequence,
        return_attention: bool = False,
    ) -> PredictionResult:
        """Predict binding affinity for a single Ab–Ag pair.

        Args:
            antibody: AntibodySequence.
            antigen: AntigenSequence.
            return_attention: Include per-residue attention weights in result.

        Returns:
            PredictionResult with binding_score, uncertainty, optional attention.
        """
        graph = build_complex_graph(
            antibody=antibody,
            antigen=antigen,
            embedder=self.embedder,
            esmfold_client=self.esmfold,
            distance_threshold=self.distance_threshold,
        )
        graph = graph.to(self.device)

        # MC Dropout uncertainty estimation
        mean_score, std_score = self.model.predict_with_uncertainty(
            graph, n_samples=self.mc_dropout_samples
        )

        attn_weights = None
        interface_residues = None

        if return_attention:
            attn = self.model.get_attention_weights(graph)  # (N,)
            attn_np = attn.cpu().numpy()

            # Identify top interface residues (highest attention in Ab CDR region)
            L_ab = graph.L_ab
            ab_attn = attn_np[:L_ab]
            cdr_mask = graph.cdr_mask[:L_ab].cpu().numpy()
            cdr_attn = ab_attn * cdr_mask

            top_k = min(10, int(cdr_mask.sum()))
            if top_k > 0:
                interface_residues = np.argsort(cdr_attn)[-top_k:][::-1].tolist()

            attn_weights = attn_np

        return PredictionResult(
            sequence_name=antibody.name,
            binding_score=float(mean_score.item()),
            uncertainty=float(std_score.item()),
            attention_weights=attn_weights,
            interface_residues=interface_residues,
        )

    def predict_batch(
        self,
        antibodies: list[AntibodySequence],
        antigen: AntigenSequence,
    ) -> list[PredictionResult]:
        """Predict binding affinity for a batch of antibodies against the same antigen.

        Args:
            antibodies: List of AntibodySequence objects.
            antigen: Target antigen (shared).

        Returns:
            List of PredictionResult, one per antibody.
        """
        results = []
        for ab in antibodies:
            try:
                result = self.predict(ab, antigen)
                results.append(result)
            except Exception as e:
                logger.warning(f"Prediction failed for {ab.name}: {e}")
                results.append(PredictionResult(
                    sequence_name=ab.name,
                    binding_score=0.0,
                    uncertainty=1.0,
                ))
        return results
