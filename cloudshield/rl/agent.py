"""Double-DQN mitigation policy and the runtime response interface."""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .env import ACTIONS, N_ACTIONS, STATE_DIM, CloudResponseEnv


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_ACTIONS, hidden: int = 128) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        # Duelling head: separates "how bad is this situation" from "which
        # action helps", which stabilises learning when most actions are poor.
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.buf: deque = deque(maxlen=capacity)

    def push(self, *transition) -> None:
        self.buf.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.from_numpy(np.stack(s)),
            torch.tensor(a, dtype=torch.int64),
            torch.tensor(r, dtype=torch.float32),
            torch.from_numpy(np.stack(s2)),
            torch.tensor(d, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buf)


@dataclass
class ResponsePlan:
    action: str
    action_index: int
    q_values: dict[str, float]
    confidence: float
    expected_containment: float
    disruption_cost: float
    target_node: int
    rationale: str

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "action_index": self.action_index,
            "q_values": {k: round(v, 4) for k, v in self.q_values.items()},
            "confidence": round(self.confidence, 4),
            "expected_containment": round(self.expected_containment, 4),
            "disruption_cost": round(self.disruption_cost, 4),
            "target_node": self.target_node,
            "rationale": self.rationale,
        }


class ResponseAgent:
    """Wraps the trained Q-network for use inside the live pipeline."""

    def __init__(self, net: QNetwork) -> None:
        self.net = net
        self.net.eval()

    @classmethod
    def load(cls, path, cfg=None) -> "ResponseAgent":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        hidden = int(ckpt.get("hidden", 128))
        net = QNetwork(hidden=hidden)
        net.load_state_dict(ckpt["state_dict"])
        return cls(net)

    def save(self, path, meta: dict | None = None) -> None:
        torch.save({"state_dict": self.net.state_dict(),
                    "hidden": self.net.value.in_features,
                    "meta": meta or {}}, path)

    @torch.no_grad()
    def act(self, state: np.ndarray) -> tuple[int, np.ndarray]:
        q = self.net(torch.from_numpy(state[None, :]).float()).numpy()[0]
        return int(q.argmax()), q

    def plan(self, state: np.ndarray, tactic: int, target_node: int) -> ResponsePlan:
        from .env import ACTION_COST, CONTAINMENT

        idx, q = self.act(state)
        exp_q = np.exp(q - q.max())
        probs = exp_q / exp_q.sum()
        return ResponsePlan(
            action=ACTIONS[idx],
            action_index=idx,
            q_values={ACTIONS[i]: float(q[i]) for i in range(N_ACTIONS)},
            confidence=float(probs[idx]),
            expected_containment=float(CONTAINMENT[idx, tactic]),
            disruption_cost=float(ACTION_COST[idx]),
            target_node=int(target_node),
            rationale=(
                f"Selected {ACTIONS[idx]} (Q={q[idx]:.2f}); it contains "
                f"{CONTAINMENT[idx, tactic]:.0%} of activity of this tactic at a disruption cost of "
                f"{ACTION_COST[idx]:.2f}, the best margin among {N_ACTIONS} available controls."
            ),
        )

    def respond(self, daeg, ctx) -> dict:
        """Live entry point: build a state vector from the DAEG and choose an action."""
        state = state_from_incident(daeg, ctx)
        plan = self.plan(state, ctx.predicted_class, ctx.asset.node_id)
        return plan.to_dict()


def state_from_incident(daeg, ctx) -> np.ndarray:
    """Project a live incident onto the same 26-d state the policy trained on."""
    from ..data.schema import CLASSES, N_CLASSES

    v = np.zeros(STATE_DIM, dtype=np.float32)
    v[: N_CLASSES][ctx.predicted_class] = 1.0
    graph = daeg.graph
    n = float(graph.n_nodes)
    comp = np.array(daeg.compromised(), dtype=np.int32)
    crit = graph.criticality[comp] if comp.size else np.zeros(1, dtype=np.float32)
    expo = graph.exposure[comp] if comp.size else np.zeros(1, dtype=np.float32)
    node = ctx.asset.node_id

    i = N_CLASSES
    v[i + 0] = float(CLASSES[ctx.predicted_class].base_severity)
    v[i + 1] = ctx.detection_confidence
    v[i + 2] = np.log1p(max(comp.size, 1)) / np.log1p(n)
    v[i + 3] = float(crit.max())
    v[i + 4] = float(crit.mean())
    v[i + 5] = min(ctx.blast_radius / max(n, 1.0), 1.0)
    v[i + 6] = np.log1p(ctx.blast_radius) / np.log1p(n)
    v[i + 7] = float(expo.max())
    v[i + 8] = ctx.asset.criticality
    v[i + 9] = ctx.asset.tier / 3.0
    v[i + 10] = np.log1p(ctx.asset.degree) / 8.0
    v[i + 11] = min(len(ctx.attack_path) / 12.0, 1.0)
    v[i + 12] = 0.0
    v[i + 13] = min(ctx.severity, 1.0)
    v[i + 14] = 0.0
    v[i + 15] = float(np.log1p(n) / np.log1p(200000.0))
    v[i + 16] = 1.0 if ctx.asset.tier == 3 else 0.0
    v[i + 17] = max((m.criticality for m in ctx.predicted_moves), default=0.0)
    return v


def evaluate_policy(agent: ResponseAgent | None, env: CloudResponseEnv, episodes: int, rng: np.random.Generator) -> dict:
    """Roll out a policy; `None` selects uniformly at random."""
    rewards, contained, damages, disruptions, steps = [], 0, [], [], []
    for _ in range(episodes):
        s = env.reset()
        total, done = 0.0, False
        info: dict = {}
        while not done:
            a = int(rng.integers(0, N_ACTIONS)) if agent is None else agent.act(s)[0]
            s, r, done, info = env.step(a)
            total += r
        rewards.append(total)
        contained += int(info.get("contained", False))
        damages.append(info.get("damage", 0.0))
        disruptions.append(info.get("disruption", 0.0))
        steps.append(info.get("steps", 0))
    return {
        "mean_reward": float(np.mean(rewards)),
        "containment_rate": contained / max(episodes, 1),
        "mean_damage": float(np.mean(damages)),
        "mean_disruption": float(np.mean(disruptions)),
        "mean_steps": float(np.mean(steps)),
        "episodes": episodes,
    }


def heuristic_policy(state: np.ndarray) -> int:
    """Always-isolate reference policy — effective but maximally disruptive."""
    return ACTIONS.index("isolate_node")
