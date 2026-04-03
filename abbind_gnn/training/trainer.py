"""Training pipeline for AbBindGNN.

Handles the full training loop:
  - DataLoader setup
  - Optimizer + scheduler
  - Train/val loop with early stopping
  - MLflow experiment tracking
  - Checkpoint saving
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data
from loguru import logger

from abbind_gnn.config import load_config, get_device
from abbind_gnn.data.dataset import BindingAffinityDataset, build_dataloaders
from abbind_gnn.data.embeddings import get_embedder
from abbind_gnn.data.synthetic import generate_synthetic_dataset
from abbind_gnn.graph.pipeline import build_complex_graph
from abbind_gnn.models.factory import build_model, save_checkpoint
from abbind_gnn.models.gnn import AbBindGNN
from abbind_gnn.types import AntibodySequence, AntigenSequence


class AbBindTrainer:
    """Training orchestrator for AbBindGNN.

    Args:
        cfg: OmegaConf config.
        device: Torch device.
        checkpoint_dir: Directory for saving checkpoints.
    """

    def __init__(self, cfg, device: torch.device, checkpoint_dir: Path) -> None:
        self.cfg = cfg
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.model = build_model(cfg).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
        self.loss_fn = nn.MSELoss()
        self._best_val_loss = float("inf")
        self._patience_counter = 0

        logger.info(f"Trainer initialized on {device}")

    def _build_graph_from_row(self, row: dict, antigen: AntigenSequence) -> Optional[Data]:
        """Build graph from a dataset row dict."""
        try:
            ab = AntibodySequence(
                sequence=row["sequence"],
                name=row.get("name", "ab"),
                heavy_chain=row["sequence"],
            )
            graph = build_complex_graph(
                antibody=ab,
                antigen=antigen,
                embedder=get_embedder(self.cfg.embeddings.esm_model),
            )
            graph.y = torch.tensor([row["binding_score"]], dtype=torch.float32)
            return graph
        except Exception as e:
            logger.debug(f"Graph build failed for {row.get('name', '?')}: {e}")
            return None

    def train_epoch(
        self,
        dataset: BindingAffinityDataset,
        antigen: AntigenSequence,
        batch_size: int = 32,
    ) -> float:
        """Run one training epoch. Returns mean train loss."""
        self.model.train()
        losses = []

        # We build graphs on-the-fly from rows
        indices = np.random.permutation(len(dataset))

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start: start + batch_size]
            graphs = []
            labels = []

            for i in batch_idx:
                row = dataset[int(i)]
                g = self._build_graph_from_row(row, antigen)
                if g is not None:
                    graphs.append(g)
                    labels.append(row["binding_score"])

            if not graphs:
                continue

            batch = Batch.from_data_list(graphs).to(self.device)
            label_tensor = torch.tensor(labels, dtype=torch.float32).to(self.device)

            self.optimizer.zero_grad()
            pred, _ = self.model(batch)
            loss = self.loss_fn(pred, label_tensor)
            loss.backward()

            if self.cfg.training.gradient_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.gradient_clip)

            self.optimizer.step()
            losses.append(loss.item())

        return float(np.mean(losses)) if losses else 0.0

    @torch.no_grad()
    def eval_epoch(
        self,
        dataset: BindingAffinityDataset,
        antigen: AntigenSequence,
        batch_size: int = 32,
    ) -> dict:
        """Evaluate on dataset. Returns loss + R² metric."""
        self.model.eval()
        losses = []
        all_pred, all_true = [], []

        for start in range(0, len(dataset), batch_size):
            batch_rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            graphs = []
            labels = []

            for row in batch_rows:
                g = self._build_graph_from_row(row, antigen)
                if g is not None:
                    graphs.append(g)
                    labels.append(row["binding_score"])

            if not graphs:
                continue

            batch = Batch.from_data_list(graphs).to(self.device)
            label_tensor = torch.tensor(labels, dtype=torch.float32).to(self.device)

            pred, _ = self.model(batch)
            loss = self.loss_fn(pred, label_tensor)
            losses.append(loss.item())
            all_pred.extend(pred.cpu().numpy().tolist())
            all_true.extend(labels)

        if not losses:
            return {"loss": float("inf"), "r2": 0.0, "mae": float("inf")}

        all_pred = np.array(all_pred)
        all_true = np.array(all_true)
        ss_res = np.sum((all_true - all_pred) ** 2)
        ss_tot = np.sum((all_true - all_true.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        return {
            "loss": float(np.mean(losses)),
            "r2": float(r2),
            "mae": float(np.mean(np.abs(all_true - all_pred))),
        }

    def fit(
        self,
        train_dataset: BindingAffinityDataset,
        val_dataset: BindingAffinityDataset,
        antigen: AntigenSequence,
    ) -> dict:
        """Full training loop with early stopping.

        Returns:
            dict with training history (train_loss, val_loss per epoch).
        """
        cfg = self.cfg.training
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.epochs
        )

        history = {"train_loss": [], "val_loss": [], "val_r2": []}

        try:
            import mlflow
            mlflow.set_experiment(cfg.mlflow_experiment)
            mlflow.start_run(run_name="abbind_gnn_training")
            _mlflow_active = True
        except Exception:
            _mlflow_active = False

        for epoch in range(cfg.epochs):
            train_loss = self.train_epoch(train_dataset, antigen, cfg.batch_size)
            val_metrics = self.eval_epoch(val_dataset, antigen, cfg.batch_size)
            val_loss = val_metrics["loss"]

            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_r2"].append(val_metrics["r2"])

            logger.info(
                f"Epoch {epoch+1:3d}/{cfg.epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_R²={val_metrics['r2']:.3f}"
            )

            if _mlflow_active:
                try:
                    mlflow.log_metrics({
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_r2": val_metrics["r2"],
                    }, step=epoch)
                except Exception:
                    pass

            # Checkpoint best
            if val_loss < self._best_val_loss:
                self._best_val_loss = val_loss
                self._patience_counter = 0
                save_checkpoint(
                    self.model,
                    self.checkpoint_dir / "best_model.pt",
                    extra={"epoch": epoch, "val_loss": val_loss},
                )
            else:
                self._patience_counter += 1
                if self._patience_counter >= cfg.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        if _mlflow_active:
            try:
                mlflow.end_run()
            except Exception:
                pass

        return history


def main() -> None:
    """CLI entry point for training."""
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg.training.epochs = args.epochs

    device = torch.device(get_device(cfg))

    # Load or generate data
    if args.synthetic or cfg.data.use_synthetic:
        _, df = generate_synthetic_dataset(n_complexes=300, seed=42)
        antigen = AntigenSequence(sequence="A" * 100, name="synthetic_antigen")
    else:
        processed = Path(cfg.data.processed_dir)
        train_path = processed / "skempi_train.csv"
        if not train_path.exists():
            logger.error("Processed data not found. Run scripts/preprocess_data.py first.")
            return
        df = pd.read_csv(train_path)
        antigen = AntigenSequence(sequence="A" * 100, name="skempi_antigen")

    train_ds, val_ds, test_ds = build_dataloaders(df, seed=cfg.data.random_seed)

    trainer = AbBindTrainer(cfg, device, Path(cfg.training.checkpoint_dir))
    history = trainer.fit(train_ds, val_ds, antigen)

    logger.success(f"Training complete. Best val loss: {trainer._best_val_loss:.4f}")


if __name__ == "__main__":
    main()
