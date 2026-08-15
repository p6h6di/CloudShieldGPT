"""Multi-stage attack campaigns walked over the cloud topology.

A campaign is an ordered list of (node, tactic, timestamp) steps that follows
real edges. Campaigns are the ground truth for three things at once:
  * the class labels of the attack records they emit,
  * the Dynamic Attack Evolution Graph the system reconstructs at runtime,
  * the next-target labels the GNN predictor is trained and scored on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..graph.topology import CloudGraph
from .schema import CAMPAIGN_CHAIN, CLASS_TARGET_TIERS

# Impact-style campaigns do not follow the intrusion chain.
_IMPACT_CLASSES = (5, 6)
_INTRUSION_SHARE = 0.70
_DWELL_RANGE_S = (90, 5400)


@dataclass
class CampaignSet:
    """Flat, column-oriented store of every campaign step."""

    campaign_id: np.ndarray   # (S,) int32
    step_idx: np.ndarray      # (S,) int16 — position within its campaign
    node: np.ndarray          # (S,) int32
    label: np.ndarray         # (S,) int8 — security class of the step
    timestamp: np.ndarray     # (S,) float64 — epoch seconds
    n_campaigns: int
    starts: np.ndarray        # (C+1,) int64 — CSR-style offsets into the columns

    @property
    def n_steps(self) -> int:
        return int(self.node.shape[0])

    def steps_of(self, cid: int) -> slice:
        return slice(int(self.starts[cid]), int(self.starts[cid + 1]))

    def transitions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(from_node, to_node, step_position) for consecutive steps."""
        same = self.campaign_id[1:] == self.campaign_id[:-1]
        idx = np.flatnonzero(same)
        return self.node[idx], self.node[idx + 1], idx

    def save(self, path) -> None:
        np.savez(
            path,
            campaign_id=self.campaign_id,
            step_idx=self.step_idx,
            node=self.node,
            label=self.label,
            timestamp=self.timestamp,
            n_campaigns=self.n_campaigns,
            starts=self.starts,
        )

    @classmethod
    def load(cls, path) -> "CampaignSet":
        z = np.load(path)
        return cls(
            campaign_id=z["campaign_id"],
            step_idx=z["step_idx"],
            node=z["node"],
            label=z["label"],
            timestamp=z["timestamp"],
            n_campaigns=int(z["n_campaigns"]),
            starts=z["starts"],
        )


def _entry_nodes(graph: CloudGraph, n: int, rng: np.random.Generator) -> np.ndarray:
    """Attackers land on internet-exposed assets far more often than internal ones."""
    w = (graph.exposure.astype(np.float64) ** 2.2) + 1e-4
    w /= w.sum()
    return rng.choice(graph.n_nodes, size=n, p=w).astype(np.int32)


def _pick_next(
    graph: CloudGraph,
    node: int,
    tactic: int,
    visited: set[int],
    rng: np.random.Generator,
) -> int | None:
    """Move along a real edge, preferring assets this tactic actually targets."""
    nbrs, _ = graph.out_neighbours(node)
    if nbrs.size == 0:
        nbrs = graph.neighbours(node)
    if nbrs.size == 0:
        return None
    if nbrs.size > 256:  # hubs: sample a manageable candidate set
        nbrs = nbrs[rng.choice(nbrs.size, size=256, replace=False)]

    tiers = graph.node_tier[nbrs]
    want = CLASS_TARGET_TIERS.get(tactic, (0, 1, 2, 3))
    w = np.where(np.isin(tiers, want), 3.0, 0.35)
    w *= 0.45 + graph.criticality[nbrs]                       # value-seeking
    w *= np.where([int(x) in visited for x in nbrs], 0.12, 1.0)  # avoid backtracking
    total = w.sum()
    if total <= 0:
        return None
    return int(rng.choice(nbrs, p=w / total))


def generate_campaigns(
    graph: CloudGraph,
    n_campaigns: int,
    rng: np.random.Generator,
    min_steps: int = 3,
    max_steps: int = 9,
    window_s: float = 30 * 24 * 3600.0,
) -> CampaignSet:
    n_intrusion = int(n_campaigns * _INTRUSION_SHARE)
    entries = _entry_nodes(graph, n_campaigns, rng)
    start_times = np.sort(rng.random(n_campaigns) * window_s * 0.94)

    cid_col, step_col, node_col, label_col, time_col = [], [], [], [], []
    starts = np.zeros(n_campaigns + 1, dtype=np.int64)
    cursor = 0

    for cid in range(n_campaigns):
        intrusion = cid < n_intrusion
        node = int(entries[cid])
        t = float(start_times[cid])
        visited: set[int] = {node}

        if intrusion:
            n_steps = int(rng.integers(min_steps, max_steps + 1))
            # Walk the kill chain, sometimes skipping or dwelling on a tactic.
            chain_pos = 0
            tactics = []
            for _ in range(n_steps):
                tactics.append(CAMPAIGN_CHAIN[min(chain_pos, len(CAMPAIGN_CHAIN) - 1)])
                chain_pos += 1 if rng.random() > 0.22 else 0
        else:
            n_steps = int(rng.integers(1, 4))
            tactics = [int(rng.choice(_IMPACT_CLASSES))] * n_steps

        for s, tactic in enumerate(tactics):
            cid_col.append(cid)
            step_col.append(s)
            node_col.append(node)
            label_col.append(tactic)
            time_col.append(t)
            cursor += 1

            nxt = _pick_next(graph, node, tactic, visited, rng)
            if nxt is None:
                break
            node = nxt
            visited.add(node)
            t += float(rng.uniform(*_DWELL_RANGE_S))
        starts[cid + 1] = cursor

    return CampaignSet(
        campaign_id=np.asarray(cid_col, dtype=np.int32),
        step_idx=np.asarray(step_col, dtype=np.int16),
        node=np.asarray(node_col, dtype=np.int32),
        label=np.asarray(label_col, dtype=np.int8),
        timestamp=np.asarray(time_col, dtype=np.float64),
        n_campaigns=n_campaigns,
        starts=starts,
    )
