"""CloudShieldGPT++ hybrid detector.

Three views of the same event are fused:

  record   — the 42-dimensional telemetry row itself;
  temporal — the asset's last K events, read by a small transformer encoder;
  graph    — the asset's position in the estate, as SGC-propagated structural
             context over the DAEG topology.

The temporal and graph branches exist for a specific reason: attenuated
("stealth") attack records carry too little per-row evidence to be classified
on their own, but they sit inside a burst on an asset whose neighbourhood and
recent history are informative. Ablations in scripts/07 isolate each branch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RecordEncoder(nn.Module):
    """Shared per-record embedding, applied to the current row and every row in
    the temporal window."""

    def __init__(self, in_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(self.net(x)))


class TemporalContext(nn.Module):
    """Transformer encoder over the asset's K most recent events."""

    def __init__(self, d_model: int, n_heads: int, n_blocks: int, ff_mult: int, dropout: float, seq_len: int) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_blocks, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.enc(tokens + self.pos[:, -tokens.size(1) :])
        # the window is already past-only, so the final position is "now"
        return self.norm(h[:, -1])


class GraphContext(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return self.net(g)


class CloudShieldDetector(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        graph_in: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_blocks: int = 2,
        ff_mult: int = 2,
        dropout: float = 0.1,
        graph_dim: int = 32,
        use_temporal: bool = True,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.use_temporal = use_temporal
        self.use_graph = use_graph

        self.record = RecordEncoder(n_features, d_model, dropout)
        fusion_in = d_model
        if use_temporal:
            self.temporal = TemporalContext(d_model, n_heads, n_blocks, ff_mult, dropout, seq_len)
            fusion_in += d_model
        if use_graph:
            self.graph = GraphContext(graph_in, graph_dim, dropout)
            fusion_in += graph_dim

        self.head = nn.Sequential(
            nn.Linear(fusion_in, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor, seq: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        parts = [self.record(x)]
        if self.use_temporal:
            b, k, f = seq.shape
            tokens = self.record(seq.reshape(b * k, f)).reshape(b, k, -1)
            parts.append(self.temporal(tokens))
        if self.use_graph:
            parts.append(self.graph(g))
        return self.head(torch.cat(parts, dim=-1))

    @torch.no_grad()
    def predict_proba(self, x, seq, g) -> torch.Tensor:
        return F.softmax(self.forward(x, seq, g), dim=-1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_detector(cfg, corpus, use_temporal: bool = True, use_graph: bool = True) -> CloudShieldDetector:
    d = cfg["detector"]
    return CloudShieldDetector(
        n_features=corpus.X.shape[1],
        n_classes=8,
        graph_in=corpus.graph_dim,
        seq_len=corpus.seq_len,
        d_model=int(d["d_model"]),
        n_heads=int(d["n_heads"]),
        n_blocks=int(d["n_blocks"]),
        ff_mult=int(d["ff_mult"]),
        dropout=float(d["dropout"]),
        graph_dim=int(d["graph_dim"]),
        use_temporal=use_temporal,
        use_graph=use_graph,
    )
