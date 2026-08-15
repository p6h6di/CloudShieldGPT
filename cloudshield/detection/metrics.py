"""Evaluation protocol shared by the system and every baseline."""
from __future__ import annotations

import numpy as np

from ..data.schema import BENIGN, CLASS_NAMES, N_CLASSES


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int = N_CLASSES) -> np.ndarray:
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def per_class_prf(cm: np.ndarray) -> dict[str, dict[str, float]]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / np.maximum(tp + fn, 1e-12)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {
        CLASS_NAMES[i]: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(cm[i].sum()),
        }
        for i in range(cm.shape[0])
    }


def false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Benign records escalated as any attack class — the paper's FPR."""
    benign = y_true == BENIGN
    if not benign.any():
        return float("nan")
    return float((y_pred[benign] != BENIGN).mean())


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, stealth: np.ndarray | None = None) -> dict:
    cm = confusion(y_true, y_pred)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(1).astype(np.float64)
    prf = per_class_prf(cm)
    f1s = np.array([prf[c]["f1"] for c in CLASS_NAMES])

    attack_true = y_true != BENIGN
    attack_pred = y_pred != BENIGN
    tp_a = int((attack_true & attack_pred).sum())
    fp_a = int((~attack_true & attack_pred).sum())
    fn_a = int((attack_true & ~attack_pred).sum())
    tn_a = int((~attack_true & ~attack_pred).sum())

    out = {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1s.mean()),
        "weighted_f1": float((f1s * support).sum() / max(support.sum(), 1e-12)),
        "macro_precision": float(np.mean([prf[c]["precision"] for c in CLASS_NAMES])),
        "macro_recall": float(np.mean([prf[c]["recall"] for c in CLASS_NAMES])),
        "fpr": false_positive_rate(y_true, y_pred),
        "balanced_accuracy": float(np.mean(tp / np.maximum(support, 1e-12))),
        "attack_detection": {
            "precision": tp_a / max(tp_a + fp_a, 1),
            "recall": tp_a / max(tp_a + fn_a, 1),
            "f1": 2 * tp_a / max(2 * tp_a + fp_a + fn_a, 1),
            "tp": tp_a, "fp": fp_a, "fn": fn_a, "tn": tn_a,
        },
        "per_class": prf,
        "confusion_matrix": cm.tolist(),
        "n": int(y_true.shape[0]),
    }
    if stealth is not None and stealth.any():
        out["stealth"] = {
            "accuracy": float((y_true[stealth] == y_pred[stealth]).mean()),
            "n": int(stealth.sum()),
        }
        clear = ~stealth
        out["clear"] = {
            "accuracy": float((y_true[clear] == y_pred[clear]).mean()),
            "n": int(clear.sum()),
        }
    return out


def decide(probs: np.ndarray, benign_threshold: float = 0.0) -> np.ndarray:
    """Argmax, but escalate off benign only when attack evidence clears a bar.

    `benign_threshold` is the minimum probability mass on the winning attack
    class required to report an attack. It is the single knob used to trade
    recall against the false-positive rate, and it is fitted on validation data
    only (see `calibrate_threshold`).
    """
    pred = probs.argmax(1).astype(np.int64)
    if benign_threshold <= 0.0:
        return pred
    attack_conf = probs[:, 1:].max(1)
    return np.where(attack_conf < benign_threshold, BENIGN, pred)


def calibrate_threshold(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    target_fpr: float,
    grid: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Smallest threshold on validation data whose FPR meets the target.

    Returns the threshold and a trace of the accuracy/FPR trade-off so the
    operating point is auditable rather than hand-picked.
    """
    grid = grid if grid is not None else np.concatenate([[0.0], np.linspace(0.30, 0.999, 90)])
    trace = []
    chosen = 0.0
    for t in grid:
        pred = decide(probs_val, t)
        fpr = false_positive_rate(y_val, pred)
        acc = float((pred == y_val).mean())
        trace.append({"threshold": float(t), "fpr": float(fpr), "accuracy": acc})
        if fpr <= target_fpr and chosen == 0.0:
            chosen = float(t)
    if chosen == 0.0:  # target unreachable — take the strictest point
        chosen = float(grid[-1])
    return chosen, {"target_fpr": target_fpr, "trace": trace}


def summarise(name: str, m: dict) -> str:
    s = (
        f"{name:<26} acc {m['accuracy']*100:6.2f}%  macroF1 {m['macro_f1']*100:6.2f}%  "
        f"wF1 {m['weighted_f1']*100:6.2f}%  FPR {m['fpr']*100:5.3f}%"
    )
    if "stealth" in m:
        s += f"  [clear {m['clear']['accuracy']*100:5.2f}% / stealth {m['stealth']['accuracy']*100:5.2f}%]"
    return s
