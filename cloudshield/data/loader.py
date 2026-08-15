"""Corpus access: scaling, split views and batching."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..graph.features import propagated_node_features
from ..graph.topology import CloudGraph
from .schema import FEATURES

# Heavy-tailed families get a log transform before standardisation.
_LOG_KINDS = {"count", "bytes", "gauge"}
LOG_MASK = np.array([f.kind in _LOG_KINDS for f in FEATURES], dtype=bool)


class FeatureScaler:
    """log1p on heavy-tailed columns, then z-score with train-split statistics."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-6)

    @classmethod
    def fit(cls, x_train: np.ndarray) -> "FeatureScaler":
        t = cls._pre(x_train)
        return cls(t.mean(axis=0), t.std(axis=0))

    @staticmethod
    def _pre(x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float32).copy()
        out[:, LOG_MASK] = np.log1p(np.clip(out[:, LOG_MASK], 0.0, None))
        return out

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (self._pre(x) - self.mean) / self.std

    def save(self, path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path) -> "FeatureScaler":
        z = np.load(path)
        return cls(z["mean"], z["std"])


@dataclass
class Corpus:
    """In-memory view of the generated corpus plus its graph context."""

    X: np.ndarray            # (N, 42) scaled
    y: np.ndarray            # (N,) int64
    node: np.ndarray
    campaign: np.ndarray
    step: np.ndarray
    timestamp: np.ndarray
    stealth: np.ndarray
    split: np.ndarray
    seq: np.ndarray          # (N, K)
    node_feat: np.ndarray    # (n_nodes, G) propagated graph context
    graph: CloudGraph
    scaler: FeatureScaler

    @property
    def n(self) -> int:
        return int(self.y.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.seq.shape[1])

    @property
    def graph_dim(self) -> int:
        return int(self.node_feat.shape[1])

    def idx(self, split: int | str) -> np.ndarray:
        code = {"train": 0, "val": 1, "test": 2}.get(split, split)
        return np.flatnonzero(self.split == code)

    def batch(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "x": self.X[idx],
            "seq": self.X[self.seq[idx]],
            "g": self.node_feat[self.node[idx]],
            "y": self.y[idx],
        }


def load_corpus(
    cfg,
    scaled_cache: bool = True,
    with_graph_features: bool = True,
    hops: int = 2,
) -> Corpus:
    d = Path(cfg["paths"]["data"])
    models = Path(cfg["paths"]["models"])
    y = np.load(d / "y.npy").astype(np.int64)
    split = np.load(d / "split.npy")

    scaler_path = models / "scaler.npz"
    cache_path = d / "X_scaled.npy"

    if scaled_cache and cache_path.exists() and scaler_path.exists():
        X = np.load(cache_path, mmap_mode="r")
        X = np.asarray(X)  # materialise: random seq gather is far faster in RAM
        scaler = FeatureScaler.load(scaler_path)
    else:
        raw = np.load(d / "X.npy", mmap_mode="r")
        tr = np.flatnonzero(split == 0)
        sample = tr[np.random.default_rng(0).choice(tr.size, size=min(400_000, tr.size), replace=False)]
        sample.sort()
        scaler = FeatureScaler.fit(np.asarray(raw[sample]))
        scaler.save(scaler_path)
        X = np.empty(raw.shape, dtype=np.float32)
        for lo in range(0, raw.shape[0], 250_000):
            hi = min(lo + 250_000, raw.shape[0])
            X[lo:hi] = scaler.transform(np.asarray(raw[lo:hi]))
        if scaled_cache:
            np.save(cache_path, X)
        del raw

    graph = CloudGraph.load(d / "graph.npz")
    if with_graph_features:
        gf_path = d / f"node_feat_h{hops}.npy"
        if gf_path.exists():
            node_feat = np.load(gf_path)
        else:
            node_feat = propagated_node_features(graph, hops=hops)
            node_feat = ((node_feat - node_feat.mean(0)) / np.maximum(node_feat.std(0), 1e-6)).astype(np.float32)
            np.save(gf_path, node_feat)
    else:
        node_feat = np.zeros((graph.n_nodes, 1), dtype=np.float32)

    return Corpus(
        X=X,
        y=y,
        node=np.load(d / "node.npy"),
        campaign=np.load(d / "campaign.npy"),
        step=np.load(d / "step.npy"),
        timestamp=np.load(d / "timestamp.npy"),
        stealth=np.load(d / "stealth.npy"),
        split=split,
        seq=np.load(d / "seq.npy"),
        node_feat=node_feat,
        graph=graph,
        scaler=scaler,
    )


def iterate_batches(
    corpus: Corpus,
    idx: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
):
    order = idx
    if shuffle:
        rng = rng or np.random.default_rng()
        order = idx[rng.permutation(idx.size)]
    for lo in range(0, order.size, batch_size):
        yield corpus.batch(order[lo : lo + batch_size])
