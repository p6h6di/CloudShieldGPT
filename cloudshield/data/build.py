"""End-to-end construction of the CloudShieldGPT++ corpus.

Produces, under artifacts/data/:
    X.npy            (N, 42) float32   raw telemetry features
    y.npy            (N,)    int8      security class
    node.npy         (N,)    int32     asset the record belongs to
    campaign.npy     (N,)    int32     owning campaign, -1 for benign
    step.npy         (N,)    int16     position in the campaign
    timestamp.npy    (N,)    float64   epoch seconds
    stealth.npy      (N,)    bool      attenuated-signature record
    split.npy        (N,)    int8      0 train / 1 val / 2 test
    seq.npy          (N, K)  int32     per-entity temporal context window
    graph.npz, campaigns.npz, manifest.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import Config
from ..graph.topology import CloudGraph, build_cloud_graph
from .campaigns import CampaignSet, generate_campaigns
from .generator import (
    TelemetrySynthesiser,
    allocate_class_counts,
    allocate_records_to_steps,
)
from .schema import BENIGN, CLASS_NAMES, N_CLASSES, N_FEATURES

WINDOW_S = 30 * 24 * 3600.0
SPLIT_NAMES = ("train", "val", "test")


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def build_corpus(cfg: Config, force: bool = False) -> dict:
    t0 = time.time()
    data_dir = Path(cfg["paths"]["data"])
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"corpus already present at {data_dir} (use --force to rebuild)")
        return json.loads(manifest_path.read_text())

    rng = np.random.default_rng(cfg["seed"])
    dcfg, gcfg, ccfg = cfg["dataset"], cfg["graph"], cfg["campaigns"]
    n_records = int(dcfg["n_records"])
    seq_len = int(dcfg["seq_len"])

    # 1. cloud topology ------------------------------------------------------
    graph = build_cloud_graph(
        n_nodes=int(gcfg["n_nodes"]),
        n_edges=int(gcfg["n_edges"]),
        rng=rng,
        attach_m=int(gcfg["attach_m"]),
        cross_tier_ratio=float(gcfg["cross_tier_ratio"]),
    )
    graph.save(data_dir / "graph.npz")
    _log(f"topology: {graph.n_nodes:,} nodes / {graph.n_edges:,} edges", t0)

    # 2. attack campaigns ----------------------------------------------------
    campaigns = generate_campaigns(
        graph,
        n_campaigns=int(ccfg["n_campaigns"]),
        rng=rng,
        min_steps=int(ccfg["min_steps"]),
        max_steps=int(ccfg["max_steps"]),
        window_s=WINDOW_S,
    )
    campaigns.save(data_dir / "campaigns.npz")
    _log(f"campaigns: {campaigns.n_campaigns:,} campaigns / {campaigns.n_steps:,} steps", t0)

    # 3. record budget -------------------------------------------------------
    class_counts = allocate_class_counts(n_records)
    per_step = allocate_records_to_steps(campaigns.label, class_counts, rng)
    n_attack = int(per_step.sum())
    n_benign = n_records - n_attack
    _log(f"budget: {n_benign:,} benign / {n_attack:,} attack records", t0)

    # 4. attack records inherit their campaign step's node, class and time ----
    a_node = np.repeat(campaigns.node, per_step)
    a_label = np.repeat(campaigns.label, per_step)
    a_camp = np.repeat(campaigns.campaign_id, per_step)
    a_step = np.repeat(campaigns.step_idx, per_step)
    # Records of one step form a burst spread over that step's dwell time.
    a_time = np.repeat(campaigns.timestamp, per_step) + rng.uniform(0, 1800, n_attack)

    # 5. benign records ------------------------------------------------------
    deg = graph.degrees.astype(np.float64) + 1.0
    w = deg / deg.sum()
    b_node = rng.choice(graph.n_nodes, size=n_benign, p=w).astype(np.int32)
    b_label = np.zeros(n_benign, dtype=np.int8)
    b_camp = np.full(n_benign, -1, dtype=np.int32)
    b_step = np.full(n_benign, -1, dtype=np.int16)
    b_time = rng.random(n_benign) * WINDOW_S

    node = np.concatenate([a_node, b_node]).astype(np.int32)
    label = np.concatenate([a_label, b_label]).astype(np.int8)
    camp = np.concatenate([a_camp, b_camp]).astype(np.int32)
    step = np.concatenate([a_step, b_step]).astype(np.int16)
    tstamp = np.concatenate([a_time, b_time]).astype(np.float64)

    # 6. order the stream chronologically ------------------------------------
    order = np.argsort(tstamp, kind="stable")
    node, label, camp, step, tstamp = node[order], label[order], camp[order], step[order], tstamp[order]
    del order, a_node, a_label, a_camp, a_step, a_time, b_node, b_label, b_camp, b_step, b_time
    _log("stream ordered chronologically", t0)

    # 7. telemetry synthesis (chunked into a memmap) -------------------------
    synth = TelemetrySynthesiser(rng, graph.node_type, dcfg)
    X = np.lib.format.open_memmap(
        data_dir / "X.npy", mode="w+", dtype=np.float32, shape=(n_records, N_FEATURES)
    )
    stealth = np.zeros(n_records, dtype=bool)
    chunk = int(dcfg["chunk_size"])
    for lo in range(0, n_records, chunk):
        hi = min(lo + chunk, n_records)
        X[lo:hi], stealth[lo:hi] = synth.synthesise(label[lo:hi], node[lo:hi])
    X.flush()
    _log(f"telemetry synthesised: {n_records:,} x {N_FEATURES} ({X.nbytes / 1e6:.0f} MB)", t0)

    # 8. observed labels carry telemetry/annotation noise ---------------------
    y = label.copy()
    noise_rate = float(dcfg["label_noise"])
    if noise_rate > 0:
        flip = np.flatnonzero(rng.random(n_records) < noise_rate)
        shift = rng.integers(1, N_CLASSES, flip.size)
        y[flip] = ((y[flip].astype(np.int64) + shift) % N_CLASSES).astype(np.int8)
        _log(f"label noise applied to {flip.size:,} records ({noise_rate:.2%})", t0)

    # 9. per-entity temporal context window -----------------------------------
    seq = _build_sequences(node, tstamp, seq_len)
    _log(f"temporal windows built (K={seq_len})", t0)

    # 10. campaign-grouped split ---------------------------------------------
    split = _make_split(camp, y, campaigns.n_campaigns, dcfg["split"], rng)
    _log("split assigned (campaign-grouped, no cross-split campaign leakage)", t0)

    for name, arr in [
        ("y", y), ("node", node), ("campaign", camp), ("step", step),
        ("timestamp", tstamp), ("stealth", stealth), ("split", split), ("seq", seq),
        ("label_true", label),
    ]:
        np.save(data_dir / f"{name}.npy", arr)

    manifest = _manifest(cfg, graph, campaigns, y, split, stealth, n_records, seq_len)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _log("corpus complete", t0)
    return manifest


def _build_sequences(node: np.ndarray, tstamp: np.ndarray, k: int) -> np.ndarray:
    """For each record, the row indices of the previous k-1 events on the same
    asset (self-padded at the start of an entity's history). Column -1 is self.
    """
    n = node.shape[0]
    order = np.lexsort((tstamp, node))          # group by node, time-ascending
    sorted_node = node[order]
    pos = np.arange(n)
    seq_sorted = np.empty((n, k), dtype=np.int32)
    for d in range(k):
        src = np.maximum(pos - d, 0)
        same = (pos - d >= 0) & (sorted_node[src] == sorted_node)
        seq_sorted[:, k - 1 - d] = np.where(same, order[src], order[pos])
    seq = np.empty((n, k), dtype=np.int32)
    seq[order] = seq_sorted
    return seq


def _make_split(camp, y, n_campaigns, ratios, rng) -> np.ndarray:
    """Whole campaigns land in a single split so attack context cannot leak."""
    tr, va, _ = ratios
    perm = rng.permutation(n_campaigns)
    c_split = np.empty(n_campaigns, dtype=np.int8)
    a, b = int(n_campaigns * tr), int(n_campaigns * (tr + va))
    c_split[perm[:a]] = 0
    c_split[perm[a:b]] = 1
    c_split[perm[b:]] = 2

    split = np.empty(camp.shape[0], dtype=np.int8)
    is_benign = camp < 0
    split[~is_benign] = c_split[camp[~is_benign]]
    r = rng.random(int(is_benign.sum()))
    b_split = np.where(r < tr, 0, np.where(r < tr + va, 1, 2)).astype(np.int8)
    split[is_benign] = b_split
    return split


def _manifest(cfg, graph, campaigns, y, split, stealth, n_records, seq_len) -> dict:
    per_split = {}
    for s, name in enumerate(SPLIT_NAMES):
        m = split == s
        counts = np.bincount(y[m], minlength=N_CLASSES)
        per_split[name] = {
            "records": int(m.sum()),
            "fraction": round(float(m.mean()), 4),
            "class_counts": {CLASS_NAMES[i]: int(c) for i, c in enumerate(counts)},
        }
    total = np.bincount(y, minlength=N_CLASSES)
    return {
        "seed": cfg["seed"],
        "records": int(n_records),
        "features": N_FEATURES,
        "classes": N_CLASSES,
        "seq_len": seq_len,
        "graph": graph.summary(),
        "campaigns": {
            "count": campaigns.n_campaigns,
            "steps": campaigns.n_steps,
            "mean_steps": round(campaigns.n_steps / campaigns.n_campaigns, 2),
        },
        "class_distribution": {CLASS_NAMES[i]: int(c) for i, c in enumerate(total)},
        "attack_fraction": round(float((y != BENIGN).mean()), 4),
        "stealth_records": int(stealth.sum()),
        "stealth_fraction_of_attacks": round(float(stealth.sum() / max((y != BENIGN).sum(), 1)), 4),
        "splits": per_split,
        "dataset_config": dict(cfg["dataset"]),
    }
