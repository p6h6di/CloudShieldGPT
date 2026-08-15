#!/usr/bin/env python
"""Stage 6 (optional) — walk through one real incident end to end.

Replays held-out events until it finds an incident matching the requested
profile, then prints the complete explainable report. Useful for a live
demo or a viva: everything shown is produced by the trained models on data
they never saw.

    python scripts/06_demo.py                     # highest-severity incident found
    python scripts/06_demo.py --autonomous        # one that triggered autonomous response
    python scripts/06_demo.py --class DATA_EXFILTRATION --multi-stage
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshield.config import artifact, load_config, seed_everything
from cloudshield.data.schema import CLASS_NAMES
from cloudshield.pipeline import CloudShieldPipeline
from cloudshield.reporting.report import build_report, save_report, to_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--scan", type=int, default=8000, help="events to scan for a match")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--autonomous", action="store_true", help="require an autonomous response")
    ap.add_argument("--multi-stage", action="store_true", help="require a reconstructed multi-asset path")
    ap.add_argument("--stealth", action="store_true", help="require an attenuated-signature record")
    ap.add_argument("--class", dest="cls", default=None, choices=CLASS_NAMES[1:])
    ap.add_argument("--save", action="store_true", help="write the report to artifacts/results/reports/")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    pipe = CloudShieldPipeline(cfg)
    corpus = pipe.corpus
    test = corpus.idx("test")
    order = test[np.argsort(corpus.timestamp[test], kind="stable")]

    want_cls = CLASS_NAMES.index(args.cls) if args.cls else None
    best = None
    scanned = 0

    for idx in order[: args.scan]:
        scanned += 1
        inc = pipe.process_event(int(idx))
        if inc is None:
            continue
        ctx = inc.context
        if want_cls is not None and ctx.predicted_class != want_cls:
            continue
        if args.autonomous and not inc.response:
            continue
        if args.multi_stage and len(ctx.attack_path) < 3:
            continue
        if args.stealth and not ctx.stealth:
            continue
        if best is None or ctx.severity > best.context.severity:
            best = inc

    if best is None:
        print(f"no incident matched the requested profile in {scanned:,} events; "
              "try --scan with a larger budget or relax the filters.")
        return

    report = build_report(best)
    print(to_markdown(report))

    ctx = best.context
    print("\n" + "=" * 78)
    print(f"ground truth class : {CLASS_NAMES[ctx.true_class]}")
    print(f"predicted class    : {CLASS_NAMES[ctx.predicted_class]}"
          f"  {'✓ correct' if ctx.true_class == ctx.predicted_class else '✗ misclassified'}")
    print(f"stealth record     : {ctx.stealth}")
    print(f"scanned            : {scanned:,} held-out events")
    print("=" * 78)

    if args.save:
        out = Path(cfg["paths"]["results"]) / "reports"
        out.mkdir(exist_ok=True)
        save_report(report, out / f"{ctx.incident_id}.json")
        print(f"\nsaved {out / (ctx.incident_id + '.json')} (+ .md)")


if __name__ == "__main__":
    main()
