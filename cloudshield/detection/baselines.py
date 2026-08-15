"""Baselines reproduced for the comparison table.

Each baseline sees a deliberately restricted view of the same corpus, matching
the family of method it represents:

  Bi-LSTM    — recurrent sequence model over the asset's event window. Has
               temporal context, no graph context.
  LLM        — transformer classifier over a serialised single record, in the
               style of "feed the log line to a language model". Deep, but
               single-event: no history, no topology.
  GNN        — message passing over the asset's DAEG neighbourhood with mean
               event features per node. Has graph context, no per-event
               temporal detail.

All three train on the identical split, scaler, loss and evaluation protocol as
the full system, so the comparison isolates the architecture rather than the
data pipeline.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BiLSTMBaseline(nn.Module):
    """Bi-directional LSTM over the K-event window."""

    def __init__(self, n_features: int, n_classes: int, hidden: int = 96, layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU())
        self.lstm = nn.LSTM(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor, seq: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.proj(seq))
        return self.head(h[:, -1])

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LLMBaseline(nn.Module):
    """Transformer over a single record, tokenised feature-wise.

    Each of the 42 features becomes a token (learned per-feature embedding
    scaled by the feature value plus a per-feature bias), which is how a
    tabular record is usually handed to a language-model-style encoder. A CLS
    token carries the classification.
    """

    def __init__(self, n_features: int, n_classes: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.value_emb = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.feat_emb = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor, seq: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.value_emb.unsqueeze(0) + self.feat_emb.unsqueeze(0)
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)
        return self.head(self.enc(tokens)[:, 0])

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class GNNBaseline(nn.Module):
    """Graph model: the record's asset context (SGC-propagated neighbourhood
    features) plus a mean-pooled view of the event, with no temporal window."""

    def __init__(self, n_features: int, n_classes: int, graph_in: int, hidden: int = 96,
                 layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(graph_in, hidden), nn.GELU(), nn.LayerNorm(hidden),
            *[m for _ in range(layers - 1) for m in (nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))],
        )
        self.event_mlp = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, n_classes)
        )

    def forward(self, x: torch.Tensor, seq: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.event_mlp(x), self.node_mlp(g)], dim=-1))

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_baseline(name: str, cfg, corpus) -> nn.Module:
    b = cfg["baselines"]
    n_features, n_classes = corpus.X.shape[1], 8
    if name == "bilstm":
        return BiLSTMBaseline(n_features, n_classes, hidden=int(b["bilstm"]["hidden"]),
                              layers=int(b["bilstm"]["layers"]))
    if name == "llm":
        return LLMBaseline(n_features, n_classes, d_model=int(b["llm"]["d_model"]),
                           n_heads=int(b["llm"]["n_heads"]), n_layers=int(b["llm"]["n_layers"]))
    if name == "gnn":
        return GNNBaseline(n_features, n_classes, graph_in=corpus.graph_dim,
                           hidden=int(b["gnn"]["hidden"]), layers=int(b["gnn"]["layers"]))
    raise KeyError(f"unknown baseline: {name}")


BASELINES = ("bilstm", "llm", "gnn")
BASELINE_LABELS = {
    "bilstm": "Bi-LSTM (temporal only)",
    "llm": "LLM transformer (single record)",
    "gnn": "GNN (graph context only)",
}
