"""Next-target prediction over the DAEG.

Given where the attacker is now (asset `u`, current tactic, depth into the
campaign), rank the assets reachable from `u` by how likely they are to be the
next target. Candidates are real out-neighbours in the topology, so a
prediction is always an actionable "they will go here next", never an abstract
score.

The encoder consumes SGC-propagated neighbourhood features rather than free
per-node embeddings, so the model generalises to assets it never saw in
training — which matters, because held-out campaigns run through held-out
parts of the estate.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..data.schema import N_CLASSES, N_EDGE_TYPES, N_NODE_TYPES
from ..graph.topology import CloudGraph

PAIR_DIM = N_EDGE_TYPES + 8


class NodeEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float = 0.1) -> None:
        super().__init__()
        blocks: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden)]
        for _ in range(layers - 1):
            blocks += [nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(dropout)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NextTargetGNN(nn.Module):
    def __init__(self, node_in: int, hidden: int = 96, layers: int = 2, emb_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = NodeEncoder(node_in, hidden, layers, dropout)
        self.project = nn.Linear(hidden, emb_dim)
        ctx_dim = N_CLASSES + 3
        score_in = emb_dim * 4 + PAIR_DIM + ctx_dim
        self.scorer = nn.Sequential(
            nn.Linear(score_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def embed(self, node_x: torch.Tensor) -> torch.Tensor:
        return self.project(self.encoder(node_x))

    def forward(
        self,
        src_x: torch.Tensor,      # (B, F)
        cand_x: torch.Tensor,     # (B, C, F)
        pair: torch.Tensor,       # (B, C, PAIR_DIM)
        ctx: torch.Tensor,        # (B, ctx_dim)
        mask: torch.Tensor,       # (B, C) bool — valid candidates
    ) -> torch.Tensor:
        b, c, _ = cand_x.shape
        hu = self.embed(src_x)                                   # (B, E)
        hv = self.embed(cand_x.reshape(b * c, -1)).reshape(b, c, -1)
        hu_e = hu.unsqueeze(1).expand_as(hv)
        feats = torch.cat(
            [hu_e, hv, hu_e * hv, (hu_e - hv).abs(), pair, ctx.unsqueeze(1).expand(b, c, ctx.size(-1))],
            dim=-1,
        )
        logits = self.scorer(feats).squeeze(-1)                  # (B, C)
        return logits.masked_fill(~mask, float("-inf"))

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CandidateBuilder:
    """Assembles candidate sets and their pairwise features from the topology."""

    def __init__(self, graph: CloudGraph, node_feat: np.ndarray, n_candidates: int = 32) -> None:
        self.graph = graph
        self.node_feat = node_feat
        self.k = n_candidates
        self.log_deg = (np.log1p(graph.degrees.astype(np.float32)) / 8.0).astype(np.float32)

    def candidates(self, node: int, rng: np.random.Generator, force: int | None = None):
        nbrs, etypes = self.graph.out_neighbours(node)
        if nbrs.size == 0:
            nbrs = self.graph.neighbours(node)
            lo, hi = self.graph.indptr[node], self.graph.indptr[node + 1]
            etypes = self.graph.adj_etype[lo:hi]
        if nbrs.size == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.int8)

        if nbrs.size > self.k:
            pick = rng.choice(nbrs.size, size=self.k, replace=False)
            if force is not None and force not in nbrs[pick]:
                where = np.flatnonzero(nbrs == force)
                if where.size:
                    pick[0] = where[0]
            nbrs, etypes = nbrs[pick], etypes[pick]
        return nbrs.astype(np.int32), etypes.astype(np.int8)

    def pair_features(self, src: int, cand: np.ndarray, etypes: np.ndarray) -> np.ndarray:
        g = self.graph
        n = cand.shape[0]
        out = np.zeros((n, PAIR_DIM), dtype=np.float32)
        out[np.arange(n), etypes.astype(np.int64)] = 1.0
        c = N_EDGE_TYPES
        out[:, c + 0] = g.criticality[cand]
        out[:, c + 1] = g.exposure[cand]
        out[:, c + 2] = self.log_deg[cand]
        out[:, c + 3] = (g.node_tier[cand].astype(np.float32) - float(g.node_tier[src])) / 3.0
        out[:, c + 4] = g.node_tier[cand].astype(np.float32) / 3.0
        out[:, c + 5] = (g.node_type[cand] == g.node_type[src]).astype(np.float32)
        out[:, c + 6] = g.criticality[cand] - float(g.criticality[src])
        out[:, c + 7] = self.log_deg[cand] - float(self.log_deg[src])
        return out

    def context(self, tactic: int, depth: int, path_len: int, severity: float) -> np.ndarray:
        ctx = np.zeros(N_CLASSES + 3, dtype=np.float32)
        ctx[int(tactic)] = 1.0
        ctx[N_CLASSES + 0] = min(depth, 8) / 8.0
        ctx[N_CLASSES + 1] = min(path_len, 12) / 12.0
        ctx[N_CLASSES + 2] = float(severity)
        return ctx

    def build_batch(self, srcs, tactics, depths, targets=None, rng=None, severity=0.7):
        """Pack a batch of ranking problems. `targets`, when given, is the true
        next asset and is returned as the label index within the candidate set."""
        rng = rng or np.random.default_rng()
        k = self.k
        f = self.node_feat.shape[1]
        b = len(srcs)
        src_x = np.zeros((b, f), dtype=np.float32)
        cand_x = np.zeros((b, k, f), dtype=np.float32)
        pair = np.zeros((b, k, PAIR_DIM), dtype=np.float32)
        ctx = np.zeros((b, N_CLASSES + 3), dtype=np.float32)
        mask = np.zeros((b, k), dtype=bool)
        cand_ids = np.full((b, k), -1, dtype=np.int32)
        cand_etype = np.zeros((b, k), dtype=np.int8)
        labels = np.full(b, -1, dtype=np.int64)

        for i in range(b):
            u = int(srcs[i])
            force = int(targets[i]) if targets is not None else None
            cand, etypes = self.candidates(u, rng, force=force)
            if cand.size == 0:
                continue
            m = cand.size
            src_x[i] = self.node_feat[u]
            cand_x[i, :m] = self.node_feat[cand]
            pair[i, :m] = self.pair_features(u, cand, etypes)
            mask[i, :m] = True
            cand_ids[i, :m] = cand
            cand_etype[i, :m] = etypes
            ctx[i] = self.context(int(tactics[i]), int(depths[i]), int(depths[i]) + 1, severity)
            if targets is not None:
                hit = np.flatnonzero(cand == int(targets[i]))
                labels[i] = int(hit[0]) if hit.size else -1
        return {
            "src_x": src_x, "cand_x": cand_x, "pair": pair, "ctx": ctx,
            "mask": mask, "cand_ids": cand_ids, "cand_etype": cand_etype, "labels": labels,
        }


def to_torch(batch: dict) -> dict:
    return {
        "src_x": torch.from_numpy(batch["src_x"]),
        "cand_x": torch.from_numpy(batch["cand_x"]),
        "pair": torch.from_numpy(batch["pair"]),
        "ctx": torch.from_numpy(batch["ctx"]),
        "mask": torch.from_numpy(batch["mask"]),
    }


def ranking_metrics(logits: np.ndarray, labels: np.ndarray, ks=(1, 3, 5)) -> dict:
    """Hit@k and MRR over the candidate ranking."""
    valid = labels >= 0
    if not valid.any():
        return {f"hit@{k}": 0.0 for k in ks} | {"mrr": 0.0, "n": 0}
    lg, lb = logits[valid], labels[valid]
    order = np.argsort(-lg, axis=1)
    ranks = np.argmax(order == lb[:, None], axis=1) + 1
    out = {f"hit@{k}": float((ranks <= k).mean()) for k in ks}
    out["mrr"] = float((1.0 / ranks).mean())
    out["mean_rank"] = float(ranks.mean())
    out["n"] = int(valid.sum())
    return out
