#!/usr/bin/env python
"""Stage 3 — train the GNN next-target predictor and fit the Graph-RAG memory."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshield.config import artifact, load_config, seed_everything
from cloudshield.data.campaigns import CampaignSet
from cloudshield.graph.features import propagated_node_features
from cloudshield.graph.topology import CloudGraph
from cloudshield.prediction.graph_rag import CampaignMemory, TechniqueKB
from cloudshield.prediction.train import campaign_splits, train_predictor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    if args.epochs:
        cfg["prediction"]["epochs"] = args.epochs
    seed_everything(cfg["seed"])

    data = Path(cfg["paths"]["data"])
    graph = CloudGraph.load(data / "graph.npz")
    campaigns = CampaignSet.load(data / "campaigns.npz")

    gf_path = data / "node_feat_h2.npy"
    if gf_path.exists():
        node_feat = np.load(gf_path)
    else:
        nf = propagated_node_features(graph, hops=2)
        node_feat = ((nf - nf.mean(0)) / np.maximum(nf.std(0), 1e-6)).astype(np.float32)
        np.save(gf_path, node_feat)

    c_split = campaign_splits(
        np.load(data / "campaign.npy"), np.load(data / "split.npy"), campaigns.n_campaigns
    )
    print(f"campaign splits: {[int((c_split == s).sum()) for s in (0, 1, 2)]}")

    # Graph-RAG memory is fitted on training campaigns only.
    memory = CampaignMemory.fit(campaigns, graph, np.flatnonzero(c_split == 0))
    memory.save(artifact(cfg, "models", "campaign_memory.json"))
    print(f"campaign memory: {memory.n_observations:,} observed transitions")

    out = train_predictor(graph, node_feat, campaigns, c_split, cfg, memory=memory)
    torch.save({"state_dict": out["model"].state_dict(),
                "node_in": node_feat.shape[1],
                "config": dict(cfg["prediction"])},
               artifact(cfg, "models", "predictor.pt"))

    kb = TechniqueKB()
    artifact(cfg, "models", "knowledge_base.json").write_text(json.dumps(kb.export(), indent=2))

    res = out["results"]
    res["knowledge_base_cards"] = len(kb.cards)
    res["campaign_memory_observations"] = memory.n_observations
    artifact(cfg, "results", "prediction.json").write_text(json.dumps(res, indent=2))

    print("\n--- next-target prediction (held-out campaigns) ---")
    for key in ("random_baseline", "rag_only", "test_gnn", "test_gnn_rag", "oracle_ceiling"):
        if key in res:
            m = res[key]
            print(f"{key:<16} hit@1 {m['hit@1']*100:5.1f}%  hit@3 {m['hit@3']*100:5.1f}%  "
                  f"hit@5 {m['hit@5']*100:5.1f}%  MRR {m['mrr']:.3f}  (n={m['n']:,})")


if __name__ == "__main__":
    main()
