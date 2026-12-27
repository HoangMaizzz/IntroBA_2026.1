"""Module 5 (Deep Learning Branch): PyTorch TabularResNet with Entity Embeddings & Focal Loss."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualTabularBlock(nn.Module):
    """Pre-norm Residual block tailored for tabular representations (Gorishniy et al., NeurIPS 2021)."""

    def __init__(self, d_hidden: int, dropout_first: float = 0.2, dropout_second: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout_first)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop2 = nn.Dropout(dropout_second)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop1(h)
        h = self.fc2(h)
        h = self.drop2(h)
        return x + h


class TabularResNet(nn.Module):
    """Tabular ResNet combining categorical Entity Embeddings and scaled continuous features."""

    def __init__(
        self,
        num_continuous: int,
        cat_cardinalities: List[Tuple[int, int]],
        d_hidden: int = 256,
        n_blocks: int = 3,
        dropout_first: float = 0.2,
        dropout_second: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_continuous = num_continuous
        self.cat_cardinalities = cat_cardinalities
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, emb_dim) for vocab_size, emb_dim in cat_cardinalities]
        )
        total_emb_dim = sum(emb_dim for _, emb_dim in cat_cardinalities)
        in_dim = num_continuous + total_emb_dim

        self.input_layer = nn.Linear(in_dim, d_hidden)
        self.blocks = nn.ModuleList(
            [
                ResidualTabularBlock(d_hidden, dropout_first=dropout_first, dropout_second=dropout_second)
                for _ in range(n_blocks)
            ]
        )
        self.head_norm = nn.LayerNorm(d_hidden)
        self.head_act = nn.SiLU()
        self.head_out = nn.Linear(d_hidden, 1)

    def embed_categoricals(self, x_cat: torch.Tensor) -> torch.Tensor:
        """Compute concatenated entity embeddings [B, sum(emb_dim)]."""
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.cat(emb_list, dim=-1)

    def forward_from_embedded(self, x_cont: torch.Tensor, x_cat_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass from continuous inputs and precomputed embeddings (for Integrated Gradients & ONNX)."""
        x = torch.cat([x_cont, x_cat_emb], dim=-1)
        h = self.input_layer(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.head_norm(h)
        h = self.head_act(h)
        return self.head_out(h).squeeze(-1)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning raw fraud logits [B]."""
        x_cat_emb = self.embed_categoricals(x_cat)
        return self.forward_from_embedded(x_cont, x_cat_emb)


class BinaryFocalLoss(nn.Module):
    """Numerically stable Binary Focal Loss operating on raw logits."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_weight = alpha_t * torch.pow(torch.clamp(1.0 - pt, min=1e-6), self.gamma)
        return (focal_weight * bce).mean()
