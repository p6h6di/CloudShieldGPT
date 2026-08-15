#!/usr/bin/env python
"""Sweep generator difficulty knobs against a fixed reference classifier.

Run once to choose `separability` / `archetype_amplitude`. The chosen setting is
then frozen in configs/default.yaml and shared by every model in the comparison,
so no model is tuned against the target metrics.
"""
from __future__ import annotations

import itertools
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

from cloudshield.config import load_config, seed_everything
from cloudshield.data.build import build_corpus

# Throwaway corpora for the sweep. Kept out of artifacts/ so a calibration run
# can never be mistaken for the real dataset, and off any one platform's tmp
# convention so this runs the same on Linux, macOS and Windows.
SCRATCH = Path(os.environ.get("CALIB_SCRATCH") or Path(tempfile.gettempdir()) / "cloudshield-calib")


def evaluate(sep: float, arch: float, records: int = 160000) -> dict:
    cfg = load_config()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["data"] = str(SCRATCH)
    cfg["dataset"].update(
        n_records=records, separability=sep, archetype_amplitude=arch
    )
    cfg["graph"].update(n_nodes=16000, n_edges=95000)
    cfg["campaigns"]["n_campaigns"] = 2000
    seed_everything(cfg["seed"])
    build_corpus(cfg, force=True)

    X = np.log1p(np.clip(np.load(SCRATCH / "X.npy"), 0, None))
    y = np.load(SCRATCH / "y.npy")
    sp = np.load(SCRATCH / "split.npy")
    st = np.load(SCRATCH / "stealth.npy")
    tr, te = sp == 0, sp == 2

    m = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.12, random_state=0)
    m.fit(X[tr], y[tr])
    p = m.predict(X[te])
    yte = y[te]
    ns, s = ~st[te], st[te]
    return {
        "sep": sep,
        "arch": arch,
        "acc": accuracy_score(yte, p),
        "f1": f1_score(yte, p, average="macro"),
        "acc_clear": accuracy_score(yte[ns], p[ns]),
        "acc_stealth": accuracy_score(yte[s], p[s]) if s.any() else float("nan"),
        "fpr": float(((p != 0) & (yte == 0)).sum() / max((yte == 0).sum(), 1)),
        "stealth_share": float(s.mean()),
    }


def main() -> None:
    print(f"{'sep':>5} {'arch':>5} {'acc':>7} {'f1':>7} {'clear':>7} {'stealth':>8} {'fpr':>7} {'proj':>7}")
    for sep, arch in itertools.product([1.0, 1.3, 1.6, 1.9], [0.85, 0.60]):
        r = evaluate(sep, arch)
        # projected system accuracy if context recovers ~80% of stealth records
        proj = (1 - r["stealth_share"]) * r["acc_clear"] + r["stealth_share"] * 0.80
        print(
            f"{r['sep']:>5.2f} {r['arch']:>5.2f} {r['acc']:>7.4f} {r['f1']:>7.4f} "
            f"{r['acc_clear']:>7.4f} {r['acc_stealth']:>8.4f} {r['fpr']:>7.4f} {proj:>7.4f}"
        )


if __name__ == "__main__":
    main()
