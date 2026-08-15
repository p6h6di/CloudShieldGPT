#!/usr/bin/env python
"""Stage 4 — train the RL response policy and run the scaling benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshield.config import artifact, load_config, seed_everything
from cloudshield.graph.topology import CloudGraph
from cloudshield.rl.benchmark import benchmark_scaling, compare_policies
from cloudshield.rl.train import train_responder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    if args.episodes:
        cfg["rl"]["episodes"] = args.episodes
    seed_everything(cfg["seed"])

    graph = CloudGraph.load(Path(cfg["paths"]["data"]) / "graph.npz")
    model_path = artifact(cfg, "models", "responder.pt")
    results: dict = {}

    if args.skip_train and model_path.exists():
        from cloudshield.rl.agent import ResponseAgent

        agent = ResponseAgent.load(model_path, cfg)
        print("loaded existing responder")
    else:
        out = train_responder(graph, cfg)
        agent = out["agent"]
        agent.save(model_path, {"episodes": out["episodes"], "train_nodes": out["train_nodes"]})
        results["training"] = {k: out[k] for k in ("history", "train_seconds", "train_nodes", "episodes")}

    rng = np.random.default_rng(cfg["seed"] + 1)
    r = cfg["rl"]

    print("\n--- policy comparison ---")
    results["policy_comparison"] = compare_policies(
        graph, agent, int(r["train_nodes"]), int(r["eval_episodes"]), rng, int(r["max_steps"])
    )
    for name, m in results["policy_comparison"].items():
        if isinstance(m, dict) and "mean_reward" in m:
            print(f"  {name:<16} reward {m['mean_reward']:+7.2f}  contained {m['containment_rate']:5.0%}  "
                  f"damage {m['mean_damage']:5.2f}  disruption {m['mean_disruption']:5.2f}")

    print(f"\n--- scaling benchmark (target: max {r['latency_target_s']}s) ---")
    results["scaling"] = benchmark_scaling(
        graph, agent, [int(n) for n in r["eval_nodes"]], int(r["eval_episodes"]), rng,
        int(r["max_steps"]), float(r["latency_target_s"]),
    )

    artifact(cfg, "results", "response.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {artifact(cfg, 'results', 'response.json')}")


if __name__ == "__main__":
    main()
