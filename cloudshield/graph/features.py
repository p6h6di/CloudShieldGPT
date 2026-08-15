"""Structural node features and their graph-propagated context.

The detector needs to know *where in the estate* a record happened — a 3 GB
egress spike from a jump box means something different than the same spike from
a public CDN origin. We give it that through two things:

  1. per-node structural attributes (type, tier, criticality, exposure, degree);
  2. those attributes smoothed over 1- and 2-hop neighbourhoods with a
     symmetric-normalised adjacency (Simple Graph Convolution).

Propagation is precomputed once with sparse matmuls, so the detector pays a
lookup rather than a message-passing pass at inference time.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..data.schema import N_NODE_TYPES
from .topology import CloudGraph

BASE_DIM = N_NODE_TYPES + 11  # 11 type one-hots + 11 scalar/structural


def node_base_features(graph: CloudGraph) -> np.ndarray:
    """(N, BASE_DIM) float32 structural attributes."""
    n = graph.n_nodes
    feats = np.zeros((n, BASE_DIM), dtype=np.float32)

    feats[np.arange(n), graph.node_type.astype(np.int64)] = 1.0
    c = N_NODE_TYPES
    deg = graph.degrees.astype(np.float32)
    out_deg = np.bincount(graph.src, minlength=n).astype(np.float32)
    in_deg = np.bincount(graph.dst, minlength=n).astype(np.float32)

    feats[:, c + 0] = graph.node_tier.astype(np.float32) / 3.0
    feats[:, c + 1] = graph.criticality
    feats[:, c + 2] = graph.exposure
    feats[:, c + 3] = np.log1p(deg) / 8.0
    feats[:, c + 4] = np.log1p(out_deg) / 8.0
    feats[:, c + 5] = np.log1p(in_deg) / 8.0

    # neighbourhood tier histogram + neighbourhood risk summary
    src_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    nbr_tier = graph.node_tier[graph.indices].astype(np.int64)
    for t in range(4):
        cnt = np.bincount(src_ids[nbr_tier == t], minlength=n).astype(np.float32)
        feats[:, c + 6 + t] = cnt / np.maximum(deg, 1.0)
    feats[:, c + 10] = (
        np.bincount(src_ids, weights=graph.criticality[graph.indices], minlength=n)
        / np.maximum(deg, 1.0)
    ).astype(np.float32)
    return feats


def normalised_adjacency(graph: CloudGraph) -> sp.csr_matrix:
    """D^-1/2 (A + I) D^-1/2 over the symmetric adjacency."""
    n = graph.n_nodes
    a = sp.csr_matrix(
        (np.ones(graph.indices.shape[0], dtype=np.float32), graph.indices, graph.indptr),
        shape=(n, n),
    )
    a = a + sp.eye(n, dtype=np.float32, format="csr")
    d = np.asarray(a.sum(axis=1)).ravel()
    dinv = sp.diags((1.0 / np.sqrt(np.maximum(d, 1e-6))).astype(np.float32))
    return (dinv @ a @ dinv).tocsr()


def propagated_node_features(graph: CloudGraph, hops: int = 2) -> np.ndarray:
    """(N, BASE_DIM * (hops + 1)) — raw attributes plus each propagation order."""
    base = node_base_features(graph)
    adj = normalised_adjacency(graph)
    parts = [base]
    cur = base
    for _ in range(hops):
        cur = (adj @ cur).astype(np.float32)
        parts.append(cur)
    return np.concatenate(parts, axis=1)
