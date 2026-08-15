"""Cloud incident-response environment.

An attacker propagates through a cloud sub-estate using the same movement
preferences as the corpus generator (value-seeking, tier-aware, along real
edges). The defender observes a compact state and picks one mitigation action
per step. Reward trades damage prevented against operational disruption, so the
learned policy is not simply "isolate everything".

Sub-estates are induced subgraphs of the real 185K-node topology sampled by
BFS, which preserves degree structure and asset mix — a 10,000-node evaluation
is a real slice of the estate, not a fresh toy graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import CLASSES, CLASS_TARGET_TIERS, N_CLASSES
from ..graph.topology import CloudGraph

ACTIONS: tuple[str, ...] = (
    "monitor",
    "snapshot_forensics",
    "block_ip",
    "revoke_credentials",
    "rotate_keys",
    "throttle_egress",
    "quarantine_container",
    "disable_iam_role",
    "segment_network",
    "isolate_node",
)
N_ACTIONS = len(ACTIONS)
STATE_DIM = 26

# Operational disruption of each action, in reward units.
ACTION_COST = np.array([0.00, 0.03, 0.10, 0.26, 0.20, 0.18, 0.40, 0.42, 0.36, 0.52], dtype=np.float32)

# P(action contains the attacker) per (action, tactic). Rows are actions,
# columns are the 8 security classes. Grounded in what each control actually
# blocks: revoking credentials stops credential abuse but not a running miner.
CONTAINMENT = np.array([
    # BEN  CRED  PRIV  LAT   EXFIL CRYPT DOS   PERS
    [0.00, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],  # monitor
    [0.00, 0.06, 0.06, 0.05, 0.05, 0.04, 0.03, 0.08],  # snapshot_forensics
    [0.00, 0.55, 0.15, 0.22, 0.40, 0.30, 0.68, 0.12],  # block_ip
    [0.00, 0.82, 0.62, 0.35, 0.25, 0.10, 0.12, 0.45],  # revoke_credentials
    [0.00, 0.60, 0.48, 0.28, 0.30, 0.08, 0.08, 0.52],  # rotate_keys
    [0.00, 0.08, 0.06, 0.18, 0.80, 0.42, 0.35, 0.10],  # throttle_egress
    [0.00, 0.12, 0.18, 0.62, 0.40, 0.85, 0.45, 0.55],  # quarantine_container
    [0.00, 0.48, 0.86, 0.40, 0.22, 0.06, 0.10, 0.72],  # disable_iam_role
    [0.00, 0.15, 0.12, 0.78, 0.55, 0.30, 0.60, 0.20],  # segment_network
    [0.00, 0.55, 0.50, 0.80, 0.75, 0.80, 0.70, 0.75],  # isolate_node
], dtype=np.float32)


@dataclass
class SubEstate:
    """Induced subgraph used as one evaluation environment."""

    n_nodes: int
    node_type: np.ndarray
    node_tier: np.ndarray
    criticality: np.ndarray
    exposure: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    global_id: np.ndarray

    def neighbours(self, node: int) -> np.ndarray:
        return self.indices[self.indptr[node] : self.indptr[node + 1]]

    def degree(self, node: int) -> int:
        return int(self.indptr[node + 1] - self.indptr[node])


def sample_subestate(graph: CloudGraph, n_nodes: int, rng: np.random.Generator) -> SubEstate:
    """BFS-induced subgraph of the requested size."""
    n_nodes = min(n_nodes, graph.n_nodes)
    seen = np.zeros(graph.n_nodes, dtype=bool)
    start = int(rng.integers(0, graph.n_nodes))
    order = [start]
    seen[start] = True
    head = 0
    while len(order) < n_nodes and head < len(order):
        nbrs = graph.neighbours(order[head])
        head += 1
        if nbrs.size > 64:
            nbrs = nbrs[rng.choice(nbrs.size, size=64, replace=False)]
        for nb in nbrs.tolist():
            if not seen[nb]:
                seen[nb] = True
                order.append(nb)
                if len(order) >= n_nodes:
                    break
    if len(order) < n_nodes:  # graph exhausted locally; top up at random
        extra = rng.choice(np.flatnonzero(~seen), size=n_nodes - len(order), replace=False)
        order.extend(extra.tolist())

    nodes = np.array(order[:n_nodes], dtype=np.int32)
    remap = np.full(graph.n_nodes, -1, dtype=np.int32)
    remap[nodes] = np.arange(nodes.size, dtype=np.int32)

    keep = (remap[graph.src] >= 0) & (remap[graph.dst] >= 0)
    s, d = remap[graph.src[keep]], remap[graph.dst[keep]]
    a = np.concatenate([s, d])
    b = np.concatenate([d, s])
    order_idx = np.argsort(a, kind="stable")
    a, b = a[order_idx], b[order_idx]
    indptr = np.zeros(nodes.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(a, minlength=nodes.size), out=indptr[1:])

    return SubEstate(
        n_nodes=int(nodes.size),
        node_type=graph.node_type[nodes],
        node_tier=graph.node_tier[nodes],
        criticality=graph.criticality[nodes],
        exposure=graph.exposure[nodes],
        indptr=indptr,
        indices=b.astype(np.int32),
        global_id=nodes,
    )


@dataclass
class EpisodeState:
    compromised: dict[int, float] = field(default_factory=dict)
    frontier: int = 0
    tactic: int = 1
    step: int = 0
    disruption: float = 0.0
    damage: float = 0.0
    contained: bool = False
    actions_taken: list[int] = field(default_factory=list)
    isolated: set[int] = field(default_factory=set)


class CloudResponseEnv:
    """Gym-style environment; no external RL dependency."""

    def __init__(self, estate: SubEstate, rng: np.random.Generator, max_steps: int = 40) -> None:
        self.estate = estate
        self.rng = rng
        self.max_steps = max_steps
        self.severity_of = np.array([c.base_severity for c in CLASSES], dtype=np.float32)
        self.state = EpisodeState()

    # --- dynamics ----------------------------------------------------------
    def reset(self) -> np.ndarray:
        e = self.estate
        w = (e.exposure.astype(np.float64) ** 2.2) + 1e-4
        entry = int(self.rng.choice(e.n_nodes, p=w / w.sum()))
        self.state = EpisodeState(compromised={entry: 0.6}, frontier=entry, tactic=1)
        return self.observe()

    def _attacker_move(self) -> None:
        """One attacker action: escalate tactic and try to take a neighbour."""
        s, e = self.state, self.estate
        if self.rng.random() < 0.45 and s.tactic < 7:
            order = [1, 2, 3, 7, 4]
            if s.tactic in order:
                i = order.index(s.tactic)
                s.tactic = order[min(i + 1, len(order) - 1)]

        nbrs = e.neighbours(s.frontier)
        nbrs = nbrs[~np.isin(nbrs, list(s.isolated))] if s.isolated else nbrs
        if nbrs.size == 0:
            s.contained = True
            return
        if nbrs.size > 128:
            nbrs = nbrs[self.rng.choice(nbrs.size, size=128, replace=False)]

        want = CLASS_TARGET_TIERS.get(s.tactic, (0, 1, 2, 3))
        w = np.where(np.isin(e.node_tier[nbrs], want), 3.0, 0.35) * (0.45 + e.criticality[nbrs])
        w = np.where(np.isin(nbrs, list(s.compromised)), 0.1, 1.0) * w
        target = int(self.rng.choice(nbrs, p=w / w.sum()))

        gain = float(e.criticality[target]) * float(self.severity_of[s.tactic])
        s.compromised[target] = min(1.0, s.compromised.get(target, 0.0) + 0.55)
        s.frontier = target
        s.damage += gain

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        s, e = self.state, self.estate
        s.step += 1
        s.actions_taken.append(int(action))

        # Defender acts first.
        p_contain = float(CONTAINMENT[action, s.tactic])
        scope = 1 + (e.degree(s.frontier) if ACTIONS[action] in ("segment_network", "isolate_node") else 0)
        cost = float(ACTION_COST[action]) * (1.0 + 0.4 * np.log1p(scope) / np.log(1 + e.n_nodes))
        cost *= 1.0 + 0.9 * float(e.criticality[s.frontier])
        s.disruption += cost

        if ACTIONS[action] in ("isolate_node", "quarantine_container", "segment_network"):
            s.isolated.add(s.frontier)

        reward = -cost
        contained = self.rng.random() < p_contain
        if contained:
            s.contained = True
            # Reward proportional to what was still at stake.
            at_risk = float(e.criticality[e.neighbours(s.frontier)].sum()) if e.degree(s.frontier) else 0.0
            reward += 1.6 + 0.35 * min(at_risk / 10.0, 3.0)
        else:
            before = s.damage
            self._attacker_move()
            reward -= (s.damage - before) * 1.15
            if e.node_tier[s.frontier] == 3:  # reached the data tier
                reward -= 0.8 * float(e.criticality[s.frontier])

        done = s.contained or s.step >= self.max_steps
        if done and not s.contained:
            reward -= 1.2  # attacker still active at the horizon
        return self.observe(), float(reward), done, {
            "contained": s.contained, "damage": s.damage, "disruption": s.disruption,
            "steps": s.step, "compromised": len(s.compromised),
        }

    # --- observation --------------------------------------------------------
    def observe(self) -> np.ndarray:
        s, e = self.state, self.estate
        v = np.zeros(STATE_DIM, dtype=np.float32)
        v[: N_CLASSES][s.tactic] = 1.0

        comp = np.fromiter(s.compromised.keys(), dtype=np.int32, count=len(s.compromised))
        vals = np.fromiter(s.compromised.values(), dtype=np.float32, count=len(s.compromised))
        n = float(e.n_nodes)

        crit = e.criticality[comp] if comp.size else np.zeros(1, dtype=np.float32)
        expo = e.exposure[comp] if comp.size else np.zeros(1, dtype=np.float32)
        blast = int(np.unique(e.indices[np.concatenate(
            [np.arange(e.indptr[c], e.indptr[c + 1]) for c in comp[:64]]
        )]).size) if comp.size else 0

        i = N_CLASSES
        v[i + 0] = float(self.severity_of[s.tactic])
        v[i + 1] = float(vals.mean()) if vals.size else 0.0
        v[i + 2] = np.log1p(comp.size) / np.log1p(n)
        v[i + 3] = float(crit.max())
        v[i + 4] = float(crit.mean())
        v[i + 5] = min(blast / max(n, 1.0), 1.0)
        v[i + 6] = np.log1p(blast) / np.log1p(n)
        v[i + 7] = float(expo.max())
        v[i + 8] = float(e.criticality[s.frontier])
        v[i + 9] = float(e.node_tier[s.frontier]) / 3.0
        v[i + 10] = np.log1p(e.degree(s.frontier)) / 8.0
        v[i + 11] = s.step / self.max_steps
        v[i + 12] = min(s.disruption / 3.0, 1.0)
        v[i + 13] = min(s.damage / 5.0, 1.0)
        v[i + 14] = len(s.isolated) / max(comp.size, 1)
        v[i + 15] = float(np.log1p(n) / np.log1p(200000.0))
        v[i + 16] = 1.0 if e.node_tier[s.frontier] == 3 else 0.0
        v[i + 17] = float(e.criticality[e.neighbours(s.frontier)].max()) if e.degree(s.frontier) else 0.0
        return v
