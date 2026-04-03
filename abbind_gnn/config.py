"""Central configuration loader — reads YAML with environment variable overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf


_DEFAULT_CONFIG = Path(__file__).parent.parent / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> DictConfig:
    """Load config from YAML file, merging optional overrides.

    Args:
        path: Path to YAML config. Defaults to configs/default.yaml.
        overrides: Dict of dot-path overrides, e.g. {"model.hidden_dim": 512}.

    Returns:
        OmegaConf DictConfig.
    """
    config_path = Path(path) if path else _DEFAULT_CONFIG
    cfg: DictConfig = OmegaConf.load(config_path)

    # Environment variable gates
    if os.environ.get("USE_ESMFOLD", "").lower() in ("1", "true", "yes"):
        OmegaConf.update(cfg, "embeddings.use_esmfold", True)

    if os.environ.get("USE_SYNTHETIC", "").lower() in ("1", "true", "yes"):
        OmegaConf.update(cfg, "data.use_synthetic", True)

    # Apply programmatic overrides
    if overrides:
        for key, value in overrides.items():
            OmegaConf.update(cfg, key, value)

    return cfg


def get_device(cfg: DictConfig) -> str:
    """Resolve compute device from config or environment."""
    import torch

    device_cfg = cfg.embeddings.device
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_cfg
