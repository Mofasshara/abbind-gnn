"""AbBind GNN — Binding affinity prediction model.

Architecture:
    1. Linear input projection: (node_dim) → hidden_dim
    2. N × GATv2Conv layers with residual connections + layer norm
    3. Interface-aware attention pooling: weighted readout over CDR + interface nodes
    4. MLP prediction head → binding score [0, 1]

Uncertainty:
    MC Dropout — dropout remains ACTIVE during inference.
    Call model.predict_with_uncertainty(data, n_samples=20) to get
    mean score + std dev across stochastic forward passes.

Attention visualization:
    GATv2Conv naturally produces per-edge attention weights.
    model.get_attention_weights(data) returns per-node aggregated
    attention for interface residue importance maps.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_add_pool
from torch_geometric.utils import softmax
from loguru import logger


class AbBindGNN(nn.Module):
    """Graph Attention Network for antibody–antigen binding prediction.

    Args:
        node_dim: Input node feature dimension (ESM-2 embed_dim + 3).
        edge_dim: Input edge feature dimension.
        hidden_dim: Internal hidden dimension.
        num_layers: Number of GATv2Conv layers.
        num_heads: Number of attention heads per layer.
        dropout: Dropout rate (applied during both training AND inference for MC Dropout).
        residual: Whether to use residual connections.
    """

    def __init__(
        self,
        node_dim: int = 1283,        # 1280 (ESM-2) + 3 (chain, CDR, pos)
        edge_dim: int = 3,           # 3 (edge type one-hot) or 4 (with distance)
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.2,
        residual: bool = True,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.residual = residual

        # Input projection: map raw node features to hidden space
        self.input_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # GATv2Conv stack
        self.conv_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()

        for i in range(num_layers):
            conv = GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_dim,
                concat=True,              # concat heads → hidden_dim
                add_self_loops=False,
            )
            self.conv_layers.append(conv)
            self.norm_layers.append(nn.LayerNorm(hidden_dim))

        # Residual projection (needed because GATv2 output dim = hidden)
        self.residual_proj = nn.Linear(hidden_dim, hidden_dim) if residual else None

        # Interface attention pooling
        # Learns to weight each node's contribution to the graph-level representation
        self.pool_attn = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # CDR-aware gating: boost CDR residue contributions
        self.cdr_gate = nn.Linear(hidden_dim, 1)

        # Prediction MLP
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),   # output ∈ [0, 1]
        )

        self._init_weights()
        n_params = sum(p.numel() for p in self.parameters())
        logger.info(f"AbBindGNN initialized: {n_params:,} parameters")

    def _init_weights(self) -> None:
        """Xavier init for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        data: Data,
        return_attention: bool = False,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Forward pass.

        Args:
            data: PyTorch Geometric Data batch.
            return_attention: If True, also return per-node attention scores.

        Returns:
            (binding_score, attention_weights)
            binding_score: Tensor of shape (batch_size,) ∈ [0, 1]
            attention_weights: (n_nodes,) or None
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = data.batch if hasattr(data, "batch") and data.batch is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        cdr_mask = data.cdr_mask if hasattr(data, "cdr_mask") else None

        # Input projection
        h = self.input_proj(x)

        # GATv2 stack
        # We store attention weights from the last layer for visualization
        last_attn_weights = None

        for i, (conv, norm) in enumerate(zip(self.conv_layers, self.norm_layers)):
            h_in = h
            if return_attention and i == self.num_layers - 1:
                h_new, (edge_idx_attn, attn_w) = conv(h, edge_index, edge_attr=edge_attr, return_attention_weights=True)
                last_attn_weights = (edge_idx_attn, attn_w)
            else:
                h_new = conv(h, edge_index, edge_attr=edge_attr)

            h_new = norm(h_new)
            h_new = F.dropout(h_new, p=self.dropout_rate, training=self.training or self._mc_dropout)
            h_new = F.gelu(h_new)

            # Residual connection
            if self.residual:
                h = h_new + self.residual_proj(h_in)
            else:
                h = h_new

        # ── Interface-aware attention pooling ────────────────────────────────
        # Compute per-node attention weight
        node_attn = self.pool_attn(h)  # (N, 1)

        # Boost CDR nodes
        if cdr_mask is not None:
            cdr_boost = self.cdr_gate(h)  # (N, 1)
            cdr_indicator = cdr_mask.float().unsqueeze(1)  # (N, 1)
            node_attn = node_attn + cdr_indicator * cdr_boost

        # Softmax within each graph in the batch
        node_attn_soft = softmax(node_attn, batch)  # (N, 1)

        # Weighted sum: graph-level representation
        graph_repr = global_add_pool(h * node_attn_soft, batch)  # (B, hidden_dim)

        # Binding score prediction
        score = self.predictor(graph_repr).squeeze(-1)  # (B,)

        if return_attention:
            # Aggregate per-node attention for visualization
            per_node_attn = node_attn_soft.squeeze(1)  # (N,)
            return score, per_node_attn

        return score, None

    # ── MC Dropout state ──────────────────────────────────────────────────────

    _mc_dropout: bool = False

    def enable_mc_dropout(self) -> None:
        """Set model to eval mode but keep dropout active (MC Dropout)."""
        self.eval()
        self._mc_dropout = True

    def disable_mc_dropout(self) -> None:
        self._mc_dropout = False

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        data: Data,
        n_samples: int = 20,
    ) -> tuple[Tensor, Tensor]:
        """MC Dropout uncertainty estimation.

        Runs n_samples stochastic forward passes with dropout active,
        returning mean prediction and standard deviation.

        Args:
            data: Input graph data.
            n_samples: Number of MC samples.

        Returns:
            (mean_score, std_score) — both shape (batch_size,)
        """
        self.enable_mc_dropout()

        scores = []
        for _ in range(n_samples):
            score, _ = self.forward(data, return_attention=False)
            scores.append(score.unsqueeze(0))  # (1, B)

        self.disable_mc_dropout()

        all_scores = torch.cat(scores, dim=0)  # (n_samples, B)
        mean_score = all_scores.mean(dim=0)
        std_score = all_scores.std(dim=0)

        return mean_score, std_score

    @torch.no_grad()
    def get_attention_weights(self, data: Data) -> Tensor:
        """Get per-node attention weights for interface visualization.

        Args:
            data: Input graph data.

        Returns:
            Tensor of shape (n_nodes,) — attention importance per residue.
        """
        was_training = self.training
        self.eval()
        _, attn = self.forward(data, return_attention=True)
        if was_training:
            self.train()
        return attn
