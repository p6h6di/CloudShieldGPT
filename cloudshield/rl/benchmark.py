"""Scaling benchmark for autonomous response.

Measures, at each estate size, how long the system takes to go from "incident
state" to "chosen mitigation action":

  state_ms     — building the 26-d observation from the live graph. This is the
                 component that actually scales with estate size, because it
                 aggregates over the compromised set and its blast radius.
  policy_ms    — Q-network forward pass. Constant in estate size.
  decision_ms  — state + policy, i.e. what an operator waits for.
  episode_s    — wall-clock to drive a full incident to containment.

Reported as mean / p95 / max, because the paper's target is a *maximum*.
"""
from __future__ import annotations

import time

import numpy as np

from .agent import ResponseAgent, evaluate_policy
from .env import N_ACTIONS, CloudResponseEnv, sample_subestate


def benchmark_scaling(
    graph,
    agent: ResponseAgent,
    node_counts: list[int],
    episodes: int,
    rng: np.random.Generator,
    max_steps: int = 40,
    latency_target_s: float = 4.7,
) -> list[dict]:
    results = []
    for n_nodes in node_counts:
        t0 = time.perf_counter()
        estate = sample_subestate(graph, n_nodes, rng)
        setup_s = time.perf_counter() - t0
        env = CloudResponseEnv(estate, rng, max_steps=max_steps)

        state_ms, policy_ms, decision_ms, episode_s = [], [], [], []
        contained, damages, disruptions, rewards = 0, [], [], []

        for _ in range(episodes):
            ep_t0 = time.perf_counter()
            t0 = time.perf_counter()
            s = env.reset()
            state_ms.append((time.perf_counter() - t0) * 1000.0)
            done, total = False, 0.0
            info: dict = {}
            while not done:
                t0 = time.perf_counter()
                a, _ = agent.act(s)
                p_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                s, r, done, info = env.step(a)
                s_ms = (time.perf_counter() - t0) * 1000.0

                policy_ms.append(p_ms)
                state_ms.append(s_ms)
                decision_ms.append(p_ms + s_ms)
                total += r
            episode_s.append(time.perf_counter() - ep_t0)
            rewards.append(total)
            contained += int(info.get("contained", False))
            damages.append(info.get("damage", 0.0))
            disruptions.append(info.get("disruption", 0.0))

        results.append({
            "nodes": estate.n_nodes,
            "requested_nodes": n_nodes,
            "edges": int(estate.indices.size // 2),
            "setup_s": round(setup_s, 4),
            "decision_ms": _stats(decision_ms),
            "state_ms": _stats(state_ms),
            "policy_ms": _stats(policy_ms),
            "episode_s": _stats(episode_s),
            "max_decision_s": round(max(decision_ms) / 1000.0, 4),
            "max_episode_s": round(max(episode_s), 4),
            "within_target": bool(max(decision_ms) / 1000.0 <= latency_target_s),
            "episode_within_target": bool(max(episode_s) <= latency_target_s),
            "containment_rate": contained / max(episodes, 1),
            "mean_reward": float(np.mean(rewards)),
            "mean_damage": float(np.mean(damages)),
            "mean_disruption": float(np.mean(disruptions)),
            "episodes": episodes,
        })
        r = results[-1]
        print(f"  {estate.n_nodes:>6,} nodes | decision mean {r['decision_ms']['mean']:.2f} ms "
              f"p95 {r['decision_ms']['p95']:.2f} ms max {r['decision_ms']['max']:.2f} ms | "
              f"episode max {r['max_episode_s']:.3f} s | contained {r['containment_rate']:.0%}", flush=True)
    return results


def compare_policies(graph, agent: ResponseAgent, n_nodes: int, episodes: int, rng: np.random.Generator,
                     max_steps: int = 40) -> dict:
    """Learned policy against random and always-isolate references."""
    from .agent import QNetwork

    estate = sample_subestate(graph, n_nodes, rng)
    env = CloudResponseEnv(estate, rng, max_steps=max_steps)

    class _Fixed:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def act(self, state):
            return self.idx, None

    from .env import ACTIONS

    return {
        "nodes": estate.n_nodes,
        "rl_policy": evaluate_policy(agent, env, episodes, rng),
        "random_policy": evaluate_policy(None, env, episodes, rng),
        "always_isolate": evaluate_policy(_Fixed(ACTIONS.index("isolate_node")), env, episodes, rng),
        "monitor_only": evaluate_policy(_Fixed(ACTIONS.index("monitor")), env, episodes, rng),
    }


def _stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "max": round(float(a.max()), 4),
        "n": int(a.size),
    }
