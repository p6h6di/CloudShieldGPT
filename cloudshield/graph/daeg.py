"""Dynamic Attack Evolution Graph.

The static topology says what *could* happen; the DAEG tracks what *is*
happening. It is an overlay that accumulates classified events into per-asset
compromise state and time-ordered attack-evolution edges, and exposes the two
things the rest of the system consumes:

  * `attack_paths()` — the ordered chains of compromised assets, ranked by
    severity and blast radius, used for visualisation and for the RL state;
  * `frontier()` — the assets an attacker currently occupies, which is where
    next-step prediction starts from.

Edges are added between two compromised assets when they are adjacent in the
topology and their events are close in time — i.e. when the observed activity
is consistent with movement along a real path rather than coincidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import BENIGN, CLASSES, CLASS_LABELS, NODE_TYPE_NAMES
from .topology import CloudGraph

DECAY_HALF_LIFE_S = 6 * 3600.0
LINK_WINDOW_S = 4 * 3600.0


@dataclass
class NodeState:
    node: int
    compromise: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    events: int = 0
    tactics: dict[int, float] = field(default_factory=dict)
    peak_confidence: float = 0.0

    @property
    def dominant_tactic(self) -> int:
        if not self.tactics:
            return BENIGN
        return max(self.tactics.items(), key=lambda kv: kv[1])[0]


@dataclass
class AttackEdge:
    src: int
    dst: int
    weight: float
    first_seen: float
    last_seen: float
    transitions: int


@dataclass
class AttackPath:
    nodes: list[int]
    tactics: list[int]
    severity: float
    blast_radius: int
    criticality: float
    start_time: float
    end_time: float

    @property
    def length(self) -> int:
        return len(self.nodes)


class DAEG:
    def __init__(self, graph: CloudGraph, decay_half_life_s: float = DECAY_HALF_LIFE_S) -> None:
        self.graph = graph
        self.decay = decay_half_life_s
        self.states: dict[int, NodeState] = {}
        self.edges: dict[tuple[int, int], AttackEdge] = {}
        self.now: float = 0.0
        self._severity = np.array([c.base_severity for c in CLASSES], dtype=np.float32)
        self._recent: list[tuple[float, int]] = []  # (timestamp, node), time-ordered
        self._ingest = 0                            # events folded in, for cache invalidation
        self._severity_cache: float | None = None
        self._severity_epoch = -1

    # --- ingestion ---------------------------------------------------------
    def observe(self, node: int, cls: int, confidence: float, timestamp: float) -> None:
        """Fold one classified event into the graph."""
        node = int(node)
        self.now = max(self.now, float(timestamp))
        if cls == BENIGN:
            return
        self._ingest += 1

        st = self.states.get(node)
        if st is None:
            st = NodeState(node=node, first_seen=timestamp)
            self.states[node] = st

        contribution = float(confidence) * float(self._severity[cls])
        st.compromise = min(1.0, self._decayed(st) + contribution * 0.55)
        st.last_seen = float(timestamp)
        st.events += 1
        st.peak_confidence = max(st.peak_confidence, float(confidence))
        st.tactics[cls] = st.tactics.get(cls, 0.0) + contribution

        self._link_recent(node, timestamp, contribution)
        self._recent.append((float(timestamp), node))
        if len(self._recent) > 4096:
            self._recent = self._recent[-2048:]

    def observe_many(self, nodes, classes, confidences, timestamps) -> None:
        order = np.argsort(np.asarray(timestamps), kind="stable")
        for i in order:
            self.observe(int(nodes[i]), int(classes[i]), float(confidences[i]), float(timestamps[i]))

    def _decayed(self, st: NodeState) -> float:
        if st.last_seen == 0.0:
            return st.compromise
        dt = max(self.now - st.last_seen, 0.0)
        return st.compromise * float(0.5 ** (dt / self.decay))

    def _link_recent(self, node: int, timestamp: float, contribution: float) -> None:
        """Connect this asset to recently-compromised topological neighbours."""
        nbrs = set(self.graph.neighbours(node).tolist())
        if not nbrs:
            return
        for ts, other in reversed(self._recent):
            if timestamp - ts > LINK_WINDOW_S:
                break
            if other == node or other not in nbrs:
                continue
            key = (other, node)
            e = self.edges.get(key)
            if e is None:
                self.edges[key] = AttackEdge(other, node, contribution, ts, timestamp, 1)
            else:
                e.weight += contribution
                e.last_seen = timestamp
                e.transitions += 1
            break  # link to the single most recent plausible predecessor

    # --- queries -----------------------------------------------------------
    def compromised(self, threshold: float = 0.15) -> list[int]:
        return [n for n, st in self.states.items() if self._decayed(st) >= threshold]

    def frontier(self, threshold: float = 0.15, top: int = 8) -> list[int]:
        """Most recently active compromised assets — where the attacker is now."""
        live = [(self._decayed(st), st.last_seen, n) for n, st in self.states.items()
                if self._decayed(st) >= threshold]
        live.sort(key=lambda t: (t[1], t[0]), reverse=True)
        return [n for _, _, n in live[:top]]

    def attack_paths(self, min_len: int = 2, top: int = 10, max_roots: int = 256) -> list[AttackPath]:
        """Maximal time-ordered chains through the attack-evolution overlay.

        Severity is scored on every candidate chain, but blast radius — the
        expensive part, since a chain through a hub touches tens of thousands
        of neighbours — is computed only for the chains actually returned.
        """
        chains = self._chains(min_len, max_roots)
        scored = [(self._severity_of(c), c) for c in chains]
        scored.sort(key=lambda t: t[0], reverse=True)
        if scored and min_len <= 1:
            # Same chain scan severity() would do — fill its cache while we're here.
            self._severity_cache, self._severity_epoch = scored[0][0], self._ingest
        return [self._to_path(c, sev) for sev, c in scored[:top]]

    def _chains(self, min_len: int, max_roots: int) -> list[list[int]]:
        succ: dict[int, list[tuple[int, float]]] = {}
        indeg: dict[int, int] = {}
        for (s, d), e in self.edges.items():
            succ.setdefault(s, []).append((d, e.last_seen))
            indeg[d] = indeg.get(d, 0) + 1
        for lst in succ.values():
            lst.sort(key=lambda t: t[1])

        roots = [n for n in self.states if indeg.get(n, 0) == 0]
        if not roots:
            roots = list(self.states)[:64]

        out = []
        for root in roots[:max_roots]:
            chain, seen = [root], {root}
            cur = root
            while True:
                nxt = next((d for d, _ in succ.get(cur, []) if d not in seen), None)
                if nxt is None or len(chain) >= 24:
                    break
                chain.append(nxt)
                seen.add(nxt)
                cur = nxt
            if len(chain) >= min_len:
                out.append(chain)
        return out

    def _severity_of(self, chain: list[int]) -> float:
        sts = [self.states[n] for n in chain]
        crit = float(self.graph.criticality[chain].max())
        compromise = float(np.mean([self._decayed(st) for st in sts]))
        return min(1.0, 0.45 * compromise + 0.40 * crit + 0.15 * min(len(chain) / 6.0, 1.0))

    def _to_path(self, chain: list[int], severity: float | None = None) -> AttackPath:
        sts = [self.states[n] for n in chain]
        return AttackPath(
            nodes=list(chain),
            tactics=[st.dominant_tactic for st in sts],
            severity=self._severity_of(chain) if severity is None else severity,
            blast_radius=self.blast_radius(chain),
            criticality=float(self.graph.criticality[chain].max()),
            start_time=min(st.first_seen for st in sts),
            end_time=max(st.last_seen for st in sts),
        )

    def severity(self) -> float:
        """Overall estate severity, driven by the worst live path.

        Cached against the ingest counter: severity only changes when an event
        is folded in, and recomputing it per read dominated pipeline latency.
        """
        if self._severity_cache is not None and self._severity_epoch == self._ingest:
            return self._severity_cache
        chains = self._chains(min_len=1, max_roots=256)
        if chains:
            sev = float(max(self._severity_of(c) for c in chains))
        elif self.states:
            sev = float(max(self._decayed(st) * self.graph.criticality[st.node]
                            for st in self.states.values()))
        else:
            sev = 0.0
        self._severity_cache, self._severity_epoch = sev, self._ingest
        return sev

    def blast_radius(self, nodes: list[int]) -> int:
        if not nodes:
            return 0
        return int(np.unique(np.concatenate([self.graph.neighbours(n) for n in nodes])).size)

    def snapshot(self, max_nodes: int = 60) -> dict:
        """Compact JSON view for the dashboard."""
        live = sorted(self.states.values(), key=lambda st: self._decayed(st), reverse=True)[:max_nodes]
        keep = {st.node for st in live}
        return {
            "nodes": [
                {
                    "id": int(st.node),
                    "type": NODE_TYPE_NAMES[int(self.graph.node_type[st.node])],
                    "tier": int(self.graph.node_tier[st.node]),
                    "compromise": round(self._decayed(st), 3),
                    "criticality": round(float(self.graph.criticality[st.node]), 3),
                    "exposure": round(float(self.graph.exposure[st.node]), 3),
                    "tactic": CLASS_LABELS[st.dominant_tactic],
                    "events": st.events,
                    "last_seen": st.last_seen,
                }
                for st in live
            ],
            "edges": [
                {"source": int(s), "target": int(d), "weight": round(e.weight, 3),
                 "transitions": e.transitions}
                for (s, d), e in self.edges.items()
                if s in keep and d in keep
            ],
            "severity": round(self.severity(), 3),
            "compromised_assets": len(self.states),
        }

    def stats(self) -> dict:
        return {
            "tracked_assets": len(self.states),
            "attack_edges": len(self.edges),
            "severity": round(self.severity(), 3),
            "paths": len(self.attack_paths(top=1000)),
        }
