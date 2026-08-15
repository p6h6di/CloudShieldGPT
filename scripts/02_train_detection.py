#!/usr/bin/env python
"""Stage 2 — train the detector, the three baselines and the ablation set.

Everything here shares one protocol: same split, same scaler, same loss, same
class weighting, same FPR-calibrated operating point fitted on validation only.
The ablation block additionally holds the training budget fixed across variants
so the branch comparison is internally fair.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshield.config import artifact, load_config, seed_everything
from cloudshield.data.loader import load_corpus
from cloudshield.detection.baselines import BASELINE_LABELS, BASELINES, build_baseline
from cloudshield.detection.metrics import decide, evaluate, summarise
from cloudshield.detection.model import build_detector
from cloudshield.detection.train import (
    fit_operating_point,
    predict,
    save_checkpoint,
    train_detector,
)

TARGET_FPR = 0.004


def run_one(model, corpus, cfg, name: str, label: str, results: dict, save: bool = True) -> dict:
    seed_everything(cfg["seed"])
    train_stats = train_detector(model, corpus, cfg, name=name)

    op = fit_operating_point(model, corpus, TARGET_FPR)
    test_idx = corpus.idx("test")
    probs = predict(model, corpus, test_idx)
    y_test, stealth = corpus.y[test_idx], corpus.stealth[test_idx]

    raw = evaluate(y_test, decide(probs), stealth)
    cal = evaluate(y_test, decide(probs, op["threshold"]), stealth)

    print(summarise(f"{name} [argmax]", raw))
    print(summarise(f"{name} [cal tau={op['threshold']:.3f}]", cal))

    entry = {
        "label": label,
        "train": train_stats,
        "threshold": op["threshold"],
        "test_argmax": raw,
        "test_calibrated": cal,
        "val_calibrated": op["val_metrics"],
    }
    results[name] = entry
    if save:
        save_checkpoint(model, artifact(cfg, "models", f"{name}.pt"),
                        {"threshold": op["threshold"], "label": label})
        np.save(artifact(cfg, "results", f"probs_{name}.npy"), probs)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--stage", choices=["all", "detector", "baselines", "ablations"], default="all")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    if args.epochs:
        cfg["detector"]["epochs"] = args.epochs
    seed_everything(cfg["seed"])

    t0 = time.time()
    corpus = load_corpus(cfg)
    print(f"corpus: {corpus.n:,} records | {corpus.X.shape[1]} features | "
          f"graph context {corpus.graph_dim}d | window K={corpus.seq_len} "
          f"({time.time()-t0:.0f}s)", flush=True)

    out_path = artifact(cfg, "results", "detection.json")
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    def flush() -> None:
        out_path.write_text(json.dumps(results, indent=2))

    # --- full system --------------------------------------------------------
    if args.stage in ("all", "detector"):
        model = build_detector(cfg, corpus)
        run_one(model, corpus, cfg, "cloudshield", "CloudShieldGPT++ (full)", results)
        flush()

    # --- baselines ----------------------------------------------------------
    if args.stage in ("all", "baselines"):
        b = cfg["baselines"]
        saved = dict(cfg["detector"])
        cfg["detector"].update(
            max_train=int(b["max_train"]), epochs=int(b["epochs"]),
            batch_size=int(b["batch_size"]), lr=float(b["lr"]),
        )
        for name in BASELINES:
            run_one(build_baseline(name, cfg, corpus), corpus, cfg,
                    name, BASELINE_LABELS[name], results)
            flush()
        cfg["detector"].update(saved)

    # --- ablations (fixed budget across variants) ---------------------------
    if args.stage in ("all", "ablations"):
        saved = dict(cfg["detector"])
        cfg["detector"].update(max_train=600_000, epochs=3)
        variants = [
            ("abl_full", "Ablation: record + temporal + graph", True, True),
            ("abl_no_graph", "Ablation: record + temporal", True, False),
            ("abl_no_temporal", "Ablation: record + graph", False, True),
            ("abl_record_only", "Ablation: record only", False, False),
        ]
        for name, label, temporal, graph in variants:
            model = build_detector(cfg, corpus, use_temporal=temporal, use_graph=graph)
            run_one(model, corpus, cfg, name, label, results, save=False)
            flush()
        cfg["detector"].update(saved)

    flush()
    print(f"\nwrote {out_path} ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
