"""ESM-2 sequence embeddings module.

Provides per-residue representations using ESM-2 (650M parameter model)
for both antibody and antigen sequences. The model is loaded once and
cached in memory for efficient batch inference.

ESMFold stub is available behind the USE_ESMFOLD=true environment variable
for full structure prediction when GPU resources permit.

Architecture note:
    ESM-2 output: [batch, seq_len, 1280] per-residue representations
    We use the final transformer layer (layer 33 for esm2_t33_650M_UR50D).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from abbind_gnn.exceptions import EmbeddingError, StructurePredictionError


# ─────────────────────────────────────────────────────────────────────────────
# Device resolution
# ─────────────────────────────────────────────────────────────────────────────

def resolve_device() -> torch.device:
    """Pick the best available device: CUDA → MPS → CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# ESM-2 Embedder
# ─────────────────────────────────────────────────────────────────────────────

class ESM2Embedder:
    """Per-residue embeddings using ESM-2.

    Usage:
        embedder = ESM2Embedder()
        embeddings = embedder.embed(["EVQLVESGG...", "DIQMTQSPS..."])
        # embeddings: list of np.ndarray of shape (L_i, 1280)
    """

    def __init__(
        self,
        model_name: str = "esm2_t33_650M_UR50D",
        layer: int = 33,
        device: Optional[torch.device] = None,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.layer = layer
        self.batch_size = batch_size
        self.device = device or resolve_device()
        self._model = None
        self._alphabet = None
        self._batch_converter = None
        logger.info(f"ESM2Embedder initialized (model={model_name}, layer={layer}, device={self.device})")

    def _load_model(self) -> None:
        """Lazy-load ESM-2 model on first use. Falls back to mock embedder if unavailable."""
        if self._model is not None:
            return

        # Allow forcing mock mode via env var (fast demo, no model download)
        if os.environ.get("USE_MOCK_ESM", "").lower() in ("1", "true", "yes"):
            logger.warning("USE_MOCK_ESM=true — using mock embedder (deterministic random vectors)")
            self._model = "mock"
            return

        try:
            import esm
        except ImportError:
            logger.warning("fair-esm not installed — using mock embedder (random Gaussian vectors). Install with: pip install fair-esm")
            self._model = "mock"
            return

        logger.info(f"Loading ESM-2 model: {self.model_name} ...")
        model, alphabet = esm.pretrained.load_model_and_alphabet(self.model_name)
        model = model.eval().to(self.device)

        self._model = model
        self._alphabet = alphabet
        self._batch_converter = alphabet.get_batch_converter()
        logger.success(f"ESM-2 loaded on {self.device}")

    def embed(
        self,
        sequences: list[str],
        names: Optional[list[str]] = None,
    ) -> list[np.ndarray]:
        """Compute per-residue ESM-2 embeddings.

        Args:
            sequences: List of amino acid sequences (single-letter codes).
            names: Optional list of sequence names (for logging).

        Returns:
            List of arrays of shape (L_i, embed_dim) — one per sequence.
            Invalid residues are masked; padding is removed.
        """
        self._load_model()

        if names is None:
            names = [f"seq_{i}" for i in range(len(sequences))]

        # Clean sequences: uppercase, strip whitespace
        clean = []
        for seq in sequences:
            seq = seq.strip().upper().replace(" ", "")
            # Replace non-standard AAs with X
            seq = "".join(c if c in "ACDEFGHIKLMNPQRSTVWYX" else "X" for c in seq)
            clean.append(seq)

        all_embeddings: list[np.ndarray] = []

        # Mock mode: return deterministic Gaussian vectors seeded by sequence hash
        if self._model == "mock":
            import hashlib
            result = []
            for seq in clean:
                seed = int(hashlib.md5(seq.encode()).hexdigest(), 16) % (2**31)
                rng = np.random.default_rng(seed)
                result.append(rng.standard_normal((len(seq), self.embed_dim)).astype(np.float32))
            return result

        # Process in batches
        for i in range(0, len(clean), self.batch_size):
            batch_seqs = clean[i: i + self.batch_size]
            batch_names = names[i: i + self.batch_size]
            batch_labels = list(zip(batch_names, batch_seqs))

            _, _, tokens = self._batch_converter(batch_labels)
            tokens = tokens.to(self.device)

            with torch.no_grad():
                results = self._model(
                    tokens,
                    repr_layers=[self.layer],
                    return_contacts=False,
                )

            reps = results["representations"][self.layer]  # (B, L+2, D) incl. BOS/EOS

            for j, seq in enumerate(batch_seqs):
                # Slice out BOS (idx 0) and EOS tokens, keep only seq length
                emb = reps[j, 1: len(seq) + 1, :].cpu().numpy()  # (L, D)
                all_embeddings.append(emb)

        return all_embeddings

    def embed_single(self, sequence: str, name: str = "seq") -> np.ndarray:
        """Embed a single sequence. Returns array of shape (L, D)."""
        return self.embed([sequence], [name])[0]

    @property
    def embed_dim(self) -> int:
        """Embedding dimension (model-dependent)."""
        dims = {
            "esm2_t6_8M_UR50D": 320,
            "esm2_t12_35M_UR50D": 480,
            "esm2_t30_150M_UR50D": 640,
            "esm2_t33_650M_UR50D": 1280,
            "esm2_t36_3B_UR50D": 2560,
        }
        return dims.get(self.model_name, 1280)


# ─────────────────────────────────────────────────────────────────────────────
# ESMFold Stub (gates behind USE_ESMFOLD env var)
# ─────────────────────────────────────────────────────────────────────────────

class ESMFoldClient:
    """ESMFold structure prediction client.

    In stub mode (default, USE_ESMFOLD=false): returns None for all predictions.
    In live mode (USE_ESMFOLD=true): calls ESMFold for 3D structure as PDB string.

    The rest of the pipeline is designed to work with embeddings-only when
    no structure is available, and to incorporate structure when it is.
    """

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self._enabled = os.environ.get("USE_ESMFOLD", "").lower() in ("1", "true", "yes")
        self.device = device or resolve_device()
        self._model = None

        if self._enabled:
            logger.info("ESMFold ENABLED (USE_ESMFOLD=true)")
        else:
            logger.info("ESMFold DISABLED — using embeddings-only mode (set USE_ESMFOLD=true to enable)")

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            import esm
            logger.info("Loading ESMFold model (this may take a few minutes on first run)...")
            self._model = esm.pretrained.esmfold_v1().eval().to(self.device)
            logger.success("ESMFold model loaded")
        except ImportError:
            raise StructurePredictionError(
                "ESMFold requires: pip install fair-esm[esmfold]. "
                "Also requires openfold. See README for full instructions."
            )

    def predict_structure(self, sequence: str) -> Optional[str]:
        """Predict 3D structure. Returns PDB string or None if disabled.

        Args:
            sequence: Amino acid sequence.

        Returns:
            PDB format string if ESMFold is enabled, else None.
        """
        if not self._enabled:
            return None

        self._load_model()

        with torch.no_grad():
            output = self._model.infer_pdb(sequence)

        return output

    def predict_batch(self, sequences: list[str]) -> list[Optional[str]]:
        """Predict structures for a batch. Returns list of PDB strings or Nones."""
        return [self.predict_structure(seq) for seq in sequences]

    @property
    def is_enabled(self) -> bool:
        return self._enabled


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singletons (lazy init)
# ─────────────────────────────────────────────────────────────────────────────

_embedder: Optional[ESM2Embedder] = None
_esmfold: Optional[ESMFoldClient] = None


def get_embedder(model_name: str = "esm2_t33_650M_UR50D", **kwargs) -> ESM2Embedder:
    """Get or create the global ESM2Embedder singleton."""
    global _embedder
    if _embedder is None:
        _embedder = ESM2Embedder(model_name=model_name, **kwargs)
    return _embedder


def get_esmfold() -> ESMFoldClient:
    """Get or create the global ESMFoldClient singleton."""
    global _esmfold
    if _esmfold is None:
        _esmfold = ESMFoldClient()
    return _esmfold
