#!/usr/bin/env python
"""Stage 1 — build the 2.45M-record corpus, topology and campaigns."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshield.config import load_config, seed_everything
from cloudshield.data.build import build_corpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="rebuild even if a corpus exists")
    ap.add_argument("--records", type=int, default=None, help="override dataset.n_records")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.records:
        cfg["dataset"]["n_records"] = args.records
    seed_everything(cfg["seed"])

    manifest = build_corpus(cfg, force=args.force)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
