"""Training and inference loops for the detector (and its ablations)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..data.loader import Corpus
from .metrics import calibrate_threshold, decide, evaluate, summarise


def _to_torch(batch: dict) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(np.ascontiguousarray(batch["x"])),
        torch.from_numpy(np.ascontiguousarray(batch["seq"])),
        torch.from_numpy(np.ascontiguousarray(batch["g"])),
        torch.from_numpy(np.ascontiguousarray(batch["y"])),
    )


def class_weights(y: np.ndarray, n_classes: int = 8, power: float = 0.5) -> torch.Tensor:
    """Mild inverse-frequency weighting — enough to lift rare classes without
    inflating the false-positive rate."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = (counts.sum() / np.maximum(counts, 1.0)) ** power
    w /= w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, corpus: Corpus, idx: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = np.empty((idx.size, 8), dtype=np.float32)
    for lo in range(0, idx.size, batch_size):
        chunk = idx[lo : lo + batch_size]
        x, seq, g, _ = _to_torch(corpus.batch(chunk))
        out[lo : lo + chunk.size] = torch.softmax(model(x, seq, g), dim=-1).numpy()
    return out


def train_detector(
    model: nn.Module,
    corpus: Corpus,
    cfg,
    name: str = "detector",
    log_every: int = 100,
) -> dict:
    d = cfg["detector"]
    rng = np.random.default_rng(cfg["seed"])
    train_idx, val_idx = corpus.idx("train"), corpus.idx("val")
    if d.get("max_train"):
        train_idx = train_idx[rng.choice(train_idx.size, size=min(int(d["max_train"]), train_idx.size), replace=False)]

    batch_size = int(d["batch_size"])
    epochs = int(d["epochs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(d["lr"]), weight_decay=float(d["weight_decay"]))
    steps_per_epoch = int(np.ceil(train_idx.size / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=float(d["lr"]), total_steps=epochs * steps_per_epoch, pct_start=0.25
    )
    crit = nn.CrossEntropyLoss(
        weight=class_weights(corpus.y[train_idx]),
        label_smoothing=float(d["label_smoothing"]),
    )

    print(f"training {name}: {model.n_params:,} params | {train_idx.size:,} samples | "
          f"{epochs} epochs x {steps_per_epoch} steps")
    history = []
    best = {"macro_f1": -1.0}
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        order = train_idx[rng.permutation(train_idx.size)]
        running, seen = 0.0, 0
        for step, lo in enumerate(range(0, order.size, batch_size)):
            chunk = order[lo : lo + batch_size]
            x, seq, g, y = _to_torch(corpus.batch(chunk))
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x, seq, g), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.detach()) * chunk.size
            seen += chunk.size
            if log_every and step % log_every == 0:
                print(f"  epoch {epoch+1}/{epochs} step {step:>4}/{steps_per_epoch} "
                      f"loss {running/max(seen,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

        val_probs = predict(model, corpus, val_idx)
        val_metrics = evaluate(corpus.y[val_idx], decide(val_probs), corpus.stealth[val_idx])
        val_metrics["epoch"] = epoch + 1
        val_metrics["train_loss"] = running / max(seen, 1)
        history.append({k: val_metrics[k] for k in ("epoch", "train_loss", "accuracy", "macro_f1", "fpr")})
        print("  " + summarise(f"val@epoch{epoch+1}", val_metrics), flush=True)

        if val_metrics["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": val_metrics["macro_f1"], "epoch": epoch + 1,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}

    if "state" in best:
        model.load_state_dict(best["state"])
        print(f"restored best epoch {best['epoch']} (val macro-F1 {best['macro_f1']*100:.2f}%)")

    return {"history": history, "best_epoch": best.get("epoch"), "train_seconds": time.time() - t0,
            "n_params": model.n_params, "n_train": int(train_idx.size)}


def fit_operating_point(model: nn.Module, corpus: Corpus, target_fpr: float) -> dict:
    """Choose the benign-escalation threshold on validation data only."""
    val_idx = corpus.idx("val")
    probs = predict(model, corpus, val_idx)
    thr, trace = calibrate_threshold(probs, corpus.y[val_idx], target_fpr)
    metrics = evaluate(corpus.y[val_idx], decide(probs, thr), corpus.stealth[val_idx])
    return {"threshold": thr, "val_metrics": metrics, "calibration": trace}


def save_checkpoint(model: nn.Module, path: Path, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
