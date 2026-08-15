"""Training and evaluation for next-target prediction."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from ..data.schema import NODE_TYPE_NAMES
from .gnn import CandidateBuilder, NextTargetGNN, ranking_metrics, to_torch


def campaign_splits(campaign: np.ndarray, split: np.ndarray, n_campaigns: int) -> np.ndarray:
    """Recover each campaign's split assignment from the record table."""
    out = np.full(n_campaigns, -1, dtype=np.int8)
    m = campaign >= 0
    out[campaign[m]] = split[m]
    return out


def build_transitions(campaigns, c_split: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    """(u -> v) moves with their tactic and depth, grouped by split."""
    cid, node, label, step = campaigns.campaign_id, campaigns.node, campaigns.label, campaigns.step_idx
    same = cid[1:] == cid[:-1]
    idx = np.flatnonzero(same)
    src, dst = node[idx], node[idx + 1]
    tactic, depth, owner = label[idx], step[idx], cid[idx]
    where = c_split[owner]
    out = {}
    for s in (0, 1, 2):
        m = where == s
        out[s] = {"src": src[m], "dst": dst[m], "tactic": tactic[m], "depth": depth[m]}
    return out


def _eval(model, builder, data, rng, batch_size, memory=None, lam=0.0, graph=None, limit=None):
    model.eval()
    n = data["src"].shape[0] if limit is None else min(limit, data["src"].shape[0])
    all_logits, all_labels = [], []
    with torch.no_grad():
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            b = builder.build_batch(
                data["src"][lo:hi], data["tactic"][lo:hi], data["depth"][lo:hi],
                targets=data["dst"][lo:hi], rng=rng,
            )
            logits = model(**to_torch(b)).numpy()
            if memory is not None and lam > 0.0:
                logits = logits + lam * _rag_prior(memory, graph, b, data, lo, hi)
            all_logits.append(logits)
            all_labels.append(b["labels"])
    return ranking_metrics(np.concatenate(all_logits), np.concatenate(all_labels))


def oracle_logits(graph, batch: dict, tactics: np.ndarray) -> np.ndarray:
    """Bayes-optimal ranking: the generator's own move-selection weights.

    This is the ceiling any predictor can reach, because the attacker's next
    hop is genuinely sampled from this distribution. Reporting it turns the
    Hit@k numbers from "is 24% good?" into "how much of the attainable signal
    did we capture?".
    """
    from ..data.schema import CLASS_TARGET_TIERS

    cand_ids, mask = batch["cand_ids"], batch["mask"]
    out = np.full(cand_ids.shape, -np.inf, dtype=np.float32)
    for i in range(cand_ids.shape[0]):
        valid = mask[i]
        if not valid.any():
            continue
        cand = cand_ids[i, valid]
        want = CLASS_TARGET_TIERS.get(int(tactics[i]), (0, 1, 2, 3))
        w = np.where(np.isin(graph.node_tier[cand], want), 3.0, 0.35)
        w = w * (0.45 + graph.criticality[cand])
        out[i, valid] = np.log(w)
    return out


def _rag_prior(memory, graph, batch, data, lo, hi) -> np.ndarray:
    """Retrieved log-probability of each candidate's asset *type*."""
    cand_ids, mask = batch["cand_ids"], batch["mask"]
    prior = np.zeros(cand_ids.shape, dtype=np.float32)
    for i in range(cand_ids.shape[0]):
        tactic = int(data["tactic"][lo + i])
        asset = NODE_TYPE_NAMES[int(graph.node_type[int(data["src"][lo + i])])]
        lp = memory.next_asset_logprob(tactic, asset, int(data["depth"][lo + i]))
        valid = mask[i]
        if not valid.any():
            continue
        types = graph.node_type[cand_ids[i, valid]]
        prior[i, valid] = np.array([lp[NODE_TYPE_NAMES[t]] for t in types], dtype=np.float32)
    return prior


def train_predictor(
    graph,
    node_feat: np.ndarray,
    campaigns,
    c_split: np.ndarray,
    cfg,
    memory=None,
) -> dict:
    p = cfg["prediction"]
    rng = np.random.default_rng(cfg["seed"])
    splits = build_transitions(campaigns, c_split)
    builder = CandidateBuilder(graph, node_feat, n_candidates=int(p["n_candidates"]))
    model = NextTargetGNN(
        node_in=node_feat.shape[1], hidden=int(p["hidden"]),
        layers=int(p["layers"]), emb_dim=int(p["emb_dim"]),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=float(p["lr"]), weight_decay=1e-5)
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    batch_size = int(p["batch_size"])
    epochs = int(p["epochs"])
    train, val, test = splits[0], splits[1], splits[2]

    print(f"next-target predictor: {model.n_params:,} params | "
          f"{train['src'].size:,} train / {val['src'].size:,} val / {test['src'].size:,} test moves")

    history, best = [], {"mrr": -1.0}
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train["src"].size)
        running, seen = 0.0, 0
        for lo in range(0, order.size, batch_size):
            sel = order[lo : lo + batch_size]
            b = builder.build_batch(
                train["src"][sel], train["tactic"][sel], train["depth"][sel],
                targets=train["dst"][sel], rng=rng,
            )
            labels = torch.from_numpy(b["labels"])
            if (labels >= 0).sum() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            loss = crit(model(**to_torch(b)), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.detach()) * sel.size
            seen += sel.size
        m = _eval(model, builder, val, rng, batch_size, limit=20000)
        m["epoch"] = epoch + 1
        m["train_loss"] = running / max(seen, 1)
        history.append(m)
        print(f"  epoch {epoch+1}/{epochs} loss {m['train_loss']:.4f} "
              f"hit@1 {m['hit@1']*100:.1f}% hit@3 {m['hit@3']*100:.1f}% MRR {m['mrr']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if m["mrr"] > best["mrr"]:
            best = {"mrr": m["mrr"], "epoch": epoch + 1,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}

    if "state" in best:
        model.load_state_dict(best["state"])

    results = {
        "n_params": model.n_params,
        "history": history,
        "best_epoch": best.get("epoch"),
        "train_seconds": time.time() - t0,
        "moves": {"train": int(train["src"].size), "val": int(val["src"].size), "test": int(test["src"].size)},
        "test_gnn": _eval(model, builder, test, rng, batch_size),
    }

    if memory is not None:
        # 0.0 is in the grid on purpose: if the learned encoder already
        # captures everything the retrieved prior knows, the honest fusion
        # weight is zero and the search should be able to say so.
        lambdas = [0.0, 0.25, 0.5, 1.0, 1.5]
        scored = [(lam, _eval(model, builder, val, rng, batch_size, memory, lam, graph, limit=20000)["mrr"])
                  for lam in lambdas]
        best_lam = max(scored, key=lambda t: t[1])[0]
        results["rag_lambda"] = best_lam
        results["rag_lambda_search"] = [{"lambda": l, "val_mrr": s} for l, s in scored]
        results["test_gnn_rag"] = _eval(model, builder, test, rng, batch_size, memory, best_lam, graph)
        results["rag_only"] = _eval(model, builder, test, rng, batch_size, memory, 50.0, graph)

    # Reference points: uniform choice (floor) and the generator's own
    # sampling distribution (ceiling).
    rand_rng = np.random.default_rng(0)
    rand_logits, orac_logits, ref_labels = [], [], []
    for lo in range(0, min(20000, test["src"].size), batch_size):
        hi = min(lo + batch_size, test["src"].size)
        b = builder.build_batch(test["src"][lo:hi], test["tactic"][lo:hi], test["depth"][lo:hi],
                                targets=test["dst"][lo:hi], rng=rand_rng)
        lg = rand_rng.random(b["mask"].shape).astype(np.float32)
        lg[~b["mask"]] = -np.inf
        rand_logits.append(lg)
        orac_logits.append(oracle_logits(graph, b, test["tactic"][lo:hi]))
        ref_labels.append(b["labels"])
    labels_ref = np.concatenate(ref_labels)
    results["random_baseline"] = ranking_metrics(np.concatenate(rand_logits), labels_ref)
    results["oracle_ceiling"] = ranking_metrics(np.concatenate(orac_logits), labels_ref)

    return {"model": model, "builder": builder, "results": results}
