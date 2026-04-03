"""Model factory — build and load AbBindGNN from config or checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from loguru import logger
from omegaconf import DictConfig

from abbind_gnn.models.gnn import AbBindGNN
from abbind_gnn.exceptions import ModelNotFoundError


def build_model(cfg: DictConfig) -> AbBindGNN:
    """Instantiate AbBindGNN from config.

    Args:
        cfg: OmegaConf config with `model` and `embeddings` sections.

    Returns:
        Untrained AbBindGNN instance.
    """
    node_dim = cfg.embeddings.embed_dim + 3   # ESM dim + chain + CDR + pos
    edge_dim = 3                               # one-hot edge type (or 4 with distance)
    if cfg.embeddings.get("use_esmfold", False):
        edge_dim = 4   # structural graphs have an extra distance feature

    model = AbBindGNN(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        dropout=cfg.model.dropout,
        residual=cfg.model.residual,
    )
    return model


def load_checkpoint(
    cfg: DictConfig,
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> AbBindGNN:
    """Load model from a saved checkpoint.

    Args:
        cfg: Config used to build the model architecture.
        checkpoint_path: Path to .pt checkpoint file.
        device: Target device. Auto-resolved if None.

    Returns:
        AbBindGNN with loaded weights, in eval mode.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise ModelNotFoundError(f"Checkpoint not found: {path}")

    if device is None:
        from abbind_gnn.config import get_device
        device = torch.device(get_device(cfg))

    model = build_model(cfg)
    state = torch.load(path, map_location=device)

    # Handle both raw state_dict and wrapped checkpoint dicts
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    elif "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    else:
        model.load_state_dict(state)

    model = model.to(device).eval()
    logger.success(f"Loaded checkpoint: {path}")
    return model


def save_checkpoint(
    model: AbBindGNN,
    path: str | Path,
    extra: Optional[dict] = None,
) -> None:
    """Save model checkpoint.

    Args:
        model: AbBindGNN instance.
        path: Destination file path (.pt).
        extra: Optional extra metadata to include in checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    logger.info(f"Checkpoint saved → {path}")
