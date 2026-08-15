"""Static cloud asset topology: 185K typed nodes, 1.25M typed edges.

Stored as CSR arrays rather than a NetworkX object — at this scale CSR keeps
neighbour lookups O(deg) and the whole graph under ~60 MB, which matters
because the GNN, the path search and the RL environment all traverse it.
Degrees follow a Chung-Lu power law, so the topology has the hub structure
real cloud estates have (a few heavily-shared roles, subnets and buckets).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.schema import (
    EDGE_TYPES,
    N_EDGE_TYPES,
    N_NODE_TYPES,
    NODE_TYPES,
    NODE_TYPE_NAMES,
)

# edge type -> (allowed source tiers, allowed destination tiers)
_EDGE_TIER_RULES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "can_assume": ((0,), (0,)),
    "authenticates": ((0,), (1,)),
    "invokes": ((1,), (1, 2)),
    "connects_to": ((2,), (2,)),
    "hosts": ((2,), (2,)),
    "reads_from": ((1, 2), (3,)),
    "writes_to": ((1, 2), (3,)),
    "trusts": ((0,), (0, 3)),
}
_EDGE_MIX = np.array([0.11, 0.09, 0.15, 0.24, 0.08, 0.16, 0.10, 0.07])


@dataclass
class CloudGraph:
    """Symmetric CSR view over a directed typed graph."""

    n_nodes: int
    node_type: np.ndarray      # (N,) int8
    node_tier: np.ndarray      # (N,) int8
    criticality: np.ndarray    # (N,) float32
    exposure: np.ndarray       # (N,) float32 — internet reachability
    src: np.ndarray            # (E,) int32 directed edge list
    dst: np.ndarray            # (E,) int32
    edge_type: np.ndarray      # (E,) int8
    indptr: np.ndarray         # (N+1,) int64 — symmetric adjacency
    indices: np.ndarray        # (2E,) int32
    adj_etype: np.ndarray      # (2E,) int8
    adj_forward: np.ndarray    # (2E,) bool — True if traversed along direction

    @property
    def n_edges(self) -> int:
        return int(self.src.shape[0])

    def neighbours(self, node: int) -> np.ndarray:
        lo, hi = self.indptr[node], self.indptr[node + 1]
        return self.indices[lo:hi]

    def out_neighbours(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """Neighbours reachable along edge direction, with their edge types."""
        lo, hi = self.indptr[node], self.indptr[node + 1]
        fwd = self.adj_forward[lo:hi]
        return self.indices[lo:hi][fwd], self.adj_etype[lo:hi][fwd]

    def degree(self, node: int) -> int:
        return int(self.indptr[node + 1] - self.indptr[node])

    @property
    def degrees(self) -> np.ndarray:
        return np.diff(self.indptr).astype(np.int32)

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            n_nodes=self.n_nodes,
            node_type=self.node_type,
            node_tier=self.node_tier,
            criticality=self.criticality,
            exposure=self.exposure,
            src=self.src,
            dst=self.dst,
            edge_type=self.edge_type,
            indptr=self.indptr,
            indices=self.indices,
            adj_etype=self.adj_etype,
            adj_forward=self.adj_forward,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CloudGraph":
        z = np.load(path)
        return cls(
            n_nodes=int(z["n_nodes"]),
            node_type=z["node_type"],
            node_tier=z["node_tier"],
            criticality=z["criticality"],
            exposure=z["exposure"],
            src=z["src"],
            dst=z["dst"],
            edge_type=z["edge_type"],
            indptr=z["indptr"],
            indices=z["indices"],
            adj_etype=z["adj_etype"],
            adj_forward=z["adj_forward"],
        )

    def summary(self) -> dict:
        deg = self.degrees
        counts = np.bincount(self.node_type, minlength=N_NODE_TYPES)
        return {
            "nodes": self.n_nodes,
            "edges": self.n_edges,
            "mean_degree": float(deg.mean()),
            "max_degree": int(deg.max()),
            "isolated_nodes": int((deg == 0).sum()),
            "node_type_counts": {NODE_TYPE_NAMES[i]: int(c) for i, c in enumerate(counts)},
            "edge_type_counts": {
                EDGE_TYPES[i]: int(c)
                for i, c in enumerate(np.bincount(self.edge_type, minlength=N_EDGE_TYPES))
            },
        }


def _weighted_choice(cum: np.ndarray, pool: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `size` nodes from `pool` with Chung-Lu activity weights."""
    r = rng.random(size) * cum[-1]
    return pool[np.searchsorted(cum, r, side="right").clip(0, pool.size - 1)]


def build_cloud_graph(
    n_nodes: int,
    n_edges: int,
    rng: np.random.Generator,
    attach_m: int = 5,
    cross_tier_ratio: float = 0.35,
) -> CloudGraph:
    shares = np.array([nt.share for nt in NODE_TYPES], dtype=np.float64)
    shares /= shares.sum()
    node_type = rng.choice(N_NODE_TYPES, size=n_nodes, p=shares).astype(np.int8)

    tier_of = np.array([nt.tier for nt in NODE_TYPES], dtype=np.int8)
    crit_of = np.array([nt.criticality for nt in NODE_TYPES], dtype=np.float32)
    node_tier = tier_of[node_type]
    criticality = np.clip(
        crit_of[node_type] + rng.normal(0.0, 0.07, n_nodes).astype(np.float32), 0.05, 1.0
    ).astype(np.float32)

    # Internet exposure: gateways and buckets are the usual front doors.
    base_exposure = np.array([0.10, 0.05, 0.08, 0.72, 0.34, 0.22, 0.18, 0.12, 0.30, 0.06, 0.03])
    exposure = np.clip(
        base_exposure[node_type] + rng.normal(0.0, 0.09, n_nodes), 0.0, 1.0
    ).astype(np.float32)

    # Chung-Lu activity weights -> power-law degrees with exponent ~2.3.
    activity = (rng.pareto(1.3, n_nodes) + 1.0).astype(np.float64)
    activity *= 1.0 + 1.6 * (node_tier == 0) + 0.8 * (node_tier == 2)

    tier_pools, tier_cums = {}, {}
    for tier in range(4):
        pool = np.flatnonzero(node_tier == tier).astype(np.int32)
        tier_pools[tier] = pool
        tier_cums[tier] = np.cumsum(activity[pool])

    quota = (_EDGE_MIX / _EDGE_MIX.sum() * n_edges * 1.18).astype(np.int64)
    src_parts, dst_parts, type_parts = [], [], []

    for et_idx, et_name in enumerate(EDGE_TYPES):
        src_tiers, dst_tiers = _EDGE_TIER_RULES[et_name]
        k = int(quota[et_idx])
        if k <= 0:
            continue
        st = rng.choice(src_tiers, size=k)
        dt = rng.choice(dst_tiers, size=k)
        s = np.empty(k, dtype=np.int32)
        d = np.empty(k, dtype=np.int32)
        for tier in set(src_tiers):
            m = st == tier
            if m.any():
                s[m] = _weighted_choice(tier_cums[tier], tier_pools[tier], int(m.sum()), rng)
        for tier in set(dst_tiers):
            m = dt == tier
            if m.any():
                d[m] = _weighted_choice(tier_cums[tier], tier_pools[tier], int(m.sum()), rng)
        src_parts.append(s)
        dst_parts.append(d)
        type_parts.append(np.full(k, et_idx, dtype=np.int8))

    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    etype = np.concatenate(type_parts)

    # Drop self-loops and duplicates, then trim to the exact edge budget.
    keep = src != dst
    src, dst, etype = src[keep], dst[keep], etype[keep]
    key = src.astype(np.int64) * n_nodes + dst.astype(np.int64)
    _, uniq = np.unique(key, return_index=True)
    uniq.sort()
    src, dst, etype = src[uniq], dst[uniq], etype[uniq]

    # Hit the edge budget exactly while leaving no asset unreachable: trim
    # surplus, connect any orphans, then drop an equal number of edges that are
    # nobody's only link. Converges in a couple of passes.
    for _ in range(6):
        if src.size > n_edges:
            src, dst, etype = _trim(src, dst, etype, n_edges, n_nodes, rng)
        elif src.size < n_edges:
            src, dst, etype = _top_up(src, dst, etype, n_edges, n_nodes, node_tier, tier_pools, tier_cums, rng)
        n_before = src.size
        src, dst, etype = _attach_orphans(src, dst, etype, n_nodes, node_tier, tier_pools, tier_cums, rng, attach_m)
        if src.size == n_before == n_edges:
            break

    indptr, indices, adj_etype, adj_forward = _build_csr(src, dst, etype, n_nodes)
    return CloudGraph(
        n_nodes=n_nodes,
        node_type=node_type,
        node_tier=node_tier,
        criticality=criticality,
        exposure=exposure,
        src=src,
        dst=dst,
        edge_type=etype,
        indptr=indptr,
        indices=indices,
        adj_etype=adj_etype,
        adj_forward=adj_forward,
    )


def _trim(src, dst, etype, n_edges, n_nodes, rng):
    """Drop surplus edges, preferring ones that are not a node's only link."""
    surplus = src.size - n_edges
    deg = np.bincount(src, minlength=n_nodes) + np.bincount(dst, minlength=n_nodes)
    removable = np.flatnonzero((deg[src] > 1) & (deg[dst] > 1))
    if removable.size < surplus:  # fall back to arbitrary edges
        removable = np.arange(src.size)
    drop = rng.choice(removable, size=surplus, replace=False)
    keep = np.ones(src.size, dtype=bool)
    keep[drop] = False
    return src[keep], dst[keep], etype[keep]


def _top_up(src, dst, etype, n_edges, n_nodes, node_tier, tier_pools, tier_cums, rng):
    need = n_edges - src.size
    existing = set((src.astype(np.int64) * n_nodes + dst.astype(np.int64)).tolist())
    add_s, add_d, add_t = [], [], []
    while len(add_s) < need:
        et_idx = int(rng.integers(0, N_EDGE_TYPES))
        st_tiers, dt_tiers = _EDGE_TIER_RULES[EDGE_TYPES[et_idx]]
        st, dt = int(rng.choice(st_tiers)), int(rng.choice(dt_tiers))
        batch = max(1024, (need - len(add_s)) * 2)
        s = _weighted_choice(tier_cums[st], tier_pools[st], batch, rng)
        d = _weighted_choice(tier_cums[dt], tier_pools[dt], batch, rng)
        for a, b in zip(s.tolist(), d.tolist()):
            if a == b:
                continue
            k = a * n_nodes + b
            if k in existing:
                continue
            existing.add(k)
            add_s.append(a)
            add_d.append(b)
            add_t.append(et_idx)
            if len(add_s) >= need:
                break
    return (
        np.concatenate([src, np.array(add_s, dtype=np.int32)]),
        np.concatenate([dst, np.array(add_d, dtype=np.int32)]),
        np.concatenate([etype, np.array(add_t, dtype=np.int8)]),
    )


def _attach_orphans(src, dst, etype, n_nodes, node_tier, tier_pools, tier_cums, rng, attach_m):
    seen = np.zeros(n_nodes, dtype=bool)
    seen[src] = True
    seen[dst] = True
    orphans = np.flatnonzero(~seen).astype(np.int32)
    if orphans.size == 0:
        return src, dst, etype
    reps = max(1, attach_m // 2)
    o = np.repeat(orphans, reps)
    partner_tier = np.clip(node_tier[o].astype(np.int32) + rng.integers(-1, 2, o.size), 0, 3)
    partner = np.empty(o.size, dtype=np.int32)
    for tier in range(4):
        m = partner_tier == tier
        if m.any():
            partner[m] = _weighted_choice(tier_cums[tier], tier_pools[tier], int(m.sum()), rng)
    keep = o != partner
    o, partner = o[keep], partner[keep]
    # keep the edge set strictly simple
    new_key = o.astype(np.int64) * n_nodes + partner.astype(np.int64)
    _, first = np.unique(new_key, return_index=True)
    first.sort()
    o, partner, new_key = o[first], partner[first], new_key[first]
    old_key = src.astype(np.int64) * n_nodes + dst.astype(np.int64)
    fresh = ~np.isin(new_key, old_key)
    o, partner = o[fresh], partner[fresh]
    et = rng.integers(0, N_EDGE_TYPES, o.size).astype(np.int8)
    return (
        np.concatenate([src, o]),
        np.concatenate([dst, partner]),
        np.concatenate([etype, et]),
    )


def _build_csr(src, dst, etype, n_nodes):
    """Symmetric CSR, remembering which half-edge follows the original direction."""
    a = np.concatenate([src, dst])
    b = np.concatenate([dst, src])
    t = np.concatenate([etype, etype])
    fwd = np.concatenate([np.ones(src.size, dtype=bool), np.zeros(src.size, dtype=bool)])

    order = np.argsort(a, kind="stable")
    a, b, t, fwd = a[order], b[order], t[order], fwd[order]
    indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(a, minlength=n_nodes), out=indptr[1:])
    return indptr, b.astype(np.int32), t.astype(np.int8), fwd
