#!/usr/bin/env python
"""Stage 5 — aggregate every result, benchmark end-to-end latency, emit figures.

Produces artifacts/results/evaluation.json plus RESULTS.md: the comparison
table against the paper's reported targets, the ablation study, the prediction
ranking table, the response benchmark, and the multi-agent decision audit.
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
from cloudshield.data.schema import CLASS_LABELS
from cloudshield.pipeline import CloudShieldPipeline
from cloudshield.reporting.report import build_report, save_report, to_markdown

PAPER_TARGETS = {
    "accuracy": 0.984,
    "macro_f1": 0.983,
    "fpr": 0.004,
    "response_latency_s": 1.2,
    "max_latency_10k_nodes_s": 4.7,
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def end_to_end_benchmark(cfg, n_events: int, sample_reports: int = 3) -> dict:
    """Replay held-out events through the complete pipeline and time every stage."""
    torch.set_num_threads(int(cfg.get("bench_threads", 4)))
    pipe = CloudShieldPipeline(cfg)
    c = pipe.corpus
    test = c.idx("test")
    order = test[np.argsort(c.timestamp[test], kind="stable")]

    stages = {k: [] for k in ("detection_ms", "graph_ms", "prediction_ms",
                              "retrieval_ms", "agents_ms", "response_ms", "total_ms")}
    decisions: dict[str, int] = {}
    autonomous, incidents, correct, benign_skipped = 0, 0, 0, 0
    per_event_ms = []
    reports_dir = Path(cfg["paths"]["results"]) / "reports"
    reports_dir.mkdir(exist_ok=True)
    # Collect exemplars during the single pass — replaying events a second time
    # would double-count them into the DAEG and skew the graph statistics.
    samples: list = []

    t_start = time.perf_counter()
    for i in order[:n_events]:
        t0 = time.perf_counter()
        inc = pipe.process_event(int(i))
        per_event_ms.append((time.perf_counter() - t0) * 1000.0)
        if inc is None:
            benign_skipped += 1
            continue
        incidents += 1
        d = inc.timings.to_dict()
        for k in stages:
            stages[k].append(d[k])
        decisions[inc.decision.decision] = decisions.get(inc.decision.decision, 0) + 1
        autonomous += int(bool(inc.response))
        if inc.context.true_class == inc.context.predicted_class:
            correct += 1
        # Rank exemplars: autonomous responses first, then multi-stage, then severity.
        samples.append((bool(inc.response), len(inc.context.attack_path), inc.context.severity, inc))
        if len(samples) > 64:  # keep the pool bounded
            samples.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
            del samples[sample_reports * 4 :]
    wall = time.perf_counter() - t_start

    samples.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    reports_saved = 0
    for *_, inc in samples[:sample_reports]:
        save_report(build_report(inc), reports_dir / f"{inc.context.incident_id}.json")
        reports_saved += 1

    def stat(v: list[float]) -> dict:
        if not v:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "n": 0}
        a = np.asarray(v)
        return {
            "mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3), "n": int(a.size),
        }

    total = stages["total_ms"]
    return {
        "events_replayed": int(min(n_events, order.size)),
        "incidents_raised": incidents,
        "benign_passed_through": benign_skipped,
        "incident_rate": round(incidents / max(min(n_events, order.size), 1), 4),
        "autonomous_responses": autonomous,
        "decisions": decisions,
        "incident_class_accuracy": round(correct / max(incidents, 1), 4),
        "stage_latency_ms": {k: stat(v) for k, v in stages.items()},
        "per_event_ms": stat(per_event_ms),
        "throughput_events_per_s": round(min(n_events, order.size) / max(wall, 1e-9), 1),
        "incident_latency_s": {
            "mean": round(float(np.mean(total)) / 1000.0, 4) if total else 0.0,
            "p95": round(float(np.percentile(total, 95)) / 1000.0, 4) if total else 0.0,
            "max": round(float(np.max(total)) / 1000.0, 4) if total else 0.0,
        },
        "agent_backend": pipe.orchestrator.backend.name,
        "reports_written": reports_saved,
    }


def figures(cfg, detection: dict, prediction: dict, response: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    out_dir = Path(cfg["paths"]["figures"])
    written = []
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                         "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False})

    # 1. model comparison
    names = ["bilstm", "llm", "gnn", "cloudshield"]
    labels = ["Bi-LSTM", "LLM", "GNN", "CloudShieldGPT++"]
    present = [(l, detection[n]["test_calibrated"]) for l, n in zip(labels, names) if n in detection]
    if present:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        x = np.arange(len(present))
        ax[0].bar(x, [m["accuracy"] * 100 for _, m in present], color="#4da3ff", width=.6)
        ax[0].axhline(PAPER_TARGETS["accuracy"] * 100, ls="--", c="#ff5470", lw=1, label="paper target")
        ax[0].set_xticks(x, [l for l, _ in present], rotation=15)
        ax[0].set_ylabel("accuracy (%)"); ax[0].set_ylim(90, 100); ax[0].legend(fontsize=7)
        ax[1].bar(x, [m["fpr"] * 100 for _, m in present], color="#ffb443", width=.6)
        ax[1].axhline(PAPER_TARGETS["fpr"] * 100, ls="--", c="#ff5470", lw=1, label="paper target")
        ax[1].set_xticks(x, [l for l, _ in present], rotation=15)
        ax[1].set_ylabel("false-positive rate (%)"); ax[1].legend(fontsize=7)
        fig.suptitle("Detection performance vs baselines", fontsize=10)
        fig.tight_layout()
        p = out_dir / "detection_comparison.png"; fig.savefig(p); plt.close(fig); written.append(str(p))

    # 2. ablation
    abl = [(k, v) for k, v in detection.items() if k.startswith("abl_")]
    if abl:
        fig, ax = plt.subplots(figsize=(6.4, 3))
        labs = [v["label"].replace("Ablation: ", "") for _, v in abl]
        acc = [v["test_calibrated"]["accuracy"] * 100 for _, v in abl]
        st = [v["test_calibrated"].get("stealth", {}).get("accuracy", 0) * 100 for _, v in abl]
        x = np.arange(len(abl))
        ax.bar(x - .19, acc, .38, label="overall", color="#4da3ff")
        ax.bar(x + .19, st, .38, label="stealth records", color="#c08bff")
        ax.set_xticks(x, labs, rotation=12, ha="right"); ax.set_ylabel("accuracy (%)")
        ax.legend(fontsize=7); ax.set_title("Branch ablation", fontsize=10)
        fig.tight_layout()
        p = out_dir / "ablation.png"; fig.savefig(p); plt.close(fig); written.append(str(p))

    # 3. response latency scaling
    if response.get("scaling"):
        s = response["scaling"]
        fig, ax = plt.subplots(figsize=(6, 3))
        n = [r["nodes"] for r in s]
        ax.plot(n, [r["decision_ms"]["mean"] for r in s], "o-", label="mean", color="#4da3ff")
        ax.plot(n, [r["decision_ms"]["p95"] for r in s], "s--", label="p95", color="#ffb443")
        ax.plot(n, [r["decision_ms"]["max"] for r in s], "^:", label="max", color="#ff5470")
        ax.axhline(PAPER_TARGETS["max_latency_10k_nodes_s"] * 1000, ls="--", c="#888", lw=1,
                   label=f"target {PAPER_TARGETS['max_latency_10k_nodes_s']}s")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("estate size (nodes)"); ax.set_ylabel("response decision latency (ms)")
        ax.legend(fontsize=7); ax.set_title("Autonomous response latency scaling", fontsize=10)
        fig.tight_layout()
        p = out_dir / "latency_scaling.png"; fig.savefig(p); plt.close(fig); written.append(str(p))

    # 4. prediction ranking
    keys = [("random_baseline", "random"), ("rag_only", "Graph-RAG only"),
            ("test_gnn", "GNN"), ("oracle_ceiling", "oracle ceiling")]
    have = [(l, prediction[k]) for k, l in keys if k in prediction]
    if have:
        fig, ax = plt.subplots(figsize=(6, 3))
        x = np.arange(len(have)); w = .26
        for i, kk in enumerate(("hit@1", "hit@3", "hit@5")):
            ax.bar(x + (i - 1) * w, [m[kk] * 100 for _, m in have], w, label=kk)
        ax.set_xticks(x, [l for l, _ in have], rotation=12, ha="right")
        ax.set_ylabel("%"); ax.legend(fontsize=7); ax.set_title("Next-target prediction", fontsize=10)
        fig.tight_layout()
        p = out_dir / "prediction.png"; fig.savefig(p); plt.close(fig); written.append(str(p))

    # 5. confusion matrix
    if "cloudshield" in detection:
        cm = np.array(detection["cloudshield"]["test_calibrated"]["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(norm, cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(8), CLASS_LABELS, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(8), CLASS_LABELS, fontsize=7)
        for i in range(8):
            for j in range(8):
                if norm[i, j] > .004:
                    ax.text(j, i, f"{norm[i, j]*100:.1f}", ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] < .6 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.grid(False)
        fig.colorbar(im, label="row-normalised %")
        ax.set_title("CloudShieldGPT++ confusion matrix", fontsize=10)
        fig.tight_layout()
        p = out_dir / "confusion_matrix.png"; fig.savefig(p); plt.close(fig); written.append(str(p))

    return written


def write_markdown(cfg, ev: dict) -> Path:
    d, pr, rs = ev["detection"], ev["prediction"], ev["response"]
    man = ev["dataset"]
    L = ["# CloudShieldGPT++ — Results", "",
         f"*Generated {time.strftime('%Y-%m-%d %H:%M')} · seed {cfg['seed']} · "
         f"agent backend `{ev['end_to_end'].get('agent_backend', 'n/a')}`*", "",
         "## 1. Experimental setup", "",
         "| Property | Configured | Realised |", "| --- | --- | --- |",
         f"| Records | 2,450,000 | {man['records']:,} |",
         f"| Features | 42 | {man['features']} |",
         f"| Classes | 8 | {man['classes']} |",
         f"| Graph nodes | 185,000 | {man['graph']['nodes']:,} |",
         f"| Graph edges | 1,250,000 | {man['graph']['edges']:,} |",
         f"| Split | 70 / 15 / 15 | {' / '.join(f'{man['splits'][s]['fraction']*100:.1f}' for s in ('train','val','test'))} |",
         f"| Attack campaigns | {cfg['campaigns']['n_campaigns']:,} | {man['campaigns']['count']:,} "
         f"({man['campaigns']['steps']:,} steps) |",
         f"| Attack record share | — | {man['attack_fraction']*100:.1f}% |",
         f"| Stealth (attenuated) attack records | — | {man['stealth_records']:,} "
         f"({man['stealth_fraction_of_attacks']*100:.1f}% of attacks) |",
         ""]

    if "cloudshield" in d:
        m = d["cloudshield"]["test_calibrated"]
        L += ["## 2. Headline metrics vs paper targets", "",
              "| Metric | Paper target | Achieved | Status |", "| --- | ---: | ---: | :---: |",
              _row("Accuracy", PAPER_TARGETS["accuracy"], m["accuracy"], True),
              _row("Macro F1", PAPER_TARGETS["macro_f1"], m["macro_f1"], True),
              _row("Weighted F1", PAPER_TARGETS["macro_f1"], m["weighted_f1"], True),
              _row("False-positive rate", PAPER_TARGETS["fpr"], m["fpr"], False)]
        e2e = ev["end_to_end"]
        lat = e2e["incident_latency_s"]
        ok = "✅" if lat["mean"] <= PAPER_TARGETS["response_latency_s"] else "❌"
        L += [f"| End-to-end incident latency (mean) | ≤ {PAPER_TARGETS['response_latency_s']} s | "
              f"{_secs(lat['mean'])} | {ok} |"]
        if rs.get("scaling"):
            big = rs["scaling"][-1]
            ok2 = "✅" if big["max_decision_s"] <= PAPER_TARGETS["max_latency_10k_nodes_s"] else "❌"
            L += [f"| Max response latency @ {big['nodes']:,} nodes | ≤ "
                  f"{PAPER_TARGETS['max_latency_10k_nodes_s']} s | {_secs(big['max_decision_s'])} | {ok2} |"]
        L.append("")

    L += ["## 3. Detection comparison", "",
          "All models share the split, scaler, loss, class weighting and the FPR-calibrated "
          "operating point fitted on validation data only.", "",
          "| Model | Accuracy | Macro F1 | Weighted F1 | FPR | Clear records | Stealth records | Params |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("bilstm", "llm", "gnn", "cloudshield"):
        if key not in d:
            continue
        e = d[key]; m = e["test_calibrated"]
        L.append(
            f"| {e['label']} | {m['accuracy']*100:.2f}% | {m['macro_f1']*100:.2f}% | "
            f"{m['weighted_f1']*100:.2f}% | {m['fpr']*100:.3f}% | "
            f"{m.get('clear', {}).get('accuracy', 0)*100:.2f}% | "
            f"{m.get('stealth', {}).get('accuracy', 0)*100:.2f}% | {e['train']['n_params']:,} |"
        )
    L.append("")

    abl = [(k, v) for k, v in d.items() if k.startswith("abl_")]
    if abl:
        L += ["## 4. Ablation — which branch does the work", "",
              "Identical budget for every variant (600k training records, 3 epochs).", "",
              "| Variant | Accuracy | Macro F1 | FPR | Clear | Stealth |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for _, v in abl:
            m = v["test_calibrated"]
            L.append(f"| {v['label'].replace('Ablation: ', '')} | {m['accuracy']*100:.2f}% | "
                     f"{m['macro_f1']*100:.2f}% | {m['fpr']*100:.3f}% | "
                     f"{m.get('clear', {}).get('accuracy', 0)*100:.2f}% | "
                     f"{m.get('stealth', {}).get('accuracy', 0)*100:.2f}% |")
        L.append("")

    if pr:
        L += ["## 5. Attack-path prediction", "",
              "Ranking the attacker's next asset among reachable candidates on held-out campaigns. "
              "The oracle row applies the generator's own move-selection distribution and is therefore "
              "the Bayes-optimal ceiling.", "",
              "| Method | Hit@1 | Hit@3 | Hit@5 | MRR |", "| --- | ---: | ---: | ---: | ---: |"]
        for k, lab in (("random_baseline", "Random"), ("rag_only", "Graph-RAG retrieval only"),
                       ("test_gnn", "GNN"), ("test_gnn_rag", "GNN + Graph-RAG fusion"),
                       ("oracle_ceiling", "**Oracle ceiling**")):
            if k in pr:
                m = pr[k]
                L.append(f"| {lab} | {m['hit@1']*100:.1f}% | {m['hit@3']*100:.1f}% | "
                         f"{m['hit@5']*100:.1f}% | {m['mrr']:.3f} |")
        L.append("")

    if rs.get("policy_comparison"):
        pc = rs["policy_comparison"]
        L += ["## 6. Autonomous response policy", "",
              f"Sub-estate of {pc['nodes']:,} assets, {cfg['rl']['eval_episodes']} episodes per policy.", "",
              "| Policy | Mean reward | Containment | Mean damage | Mean disruption | Steps |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for k, lab in (("rl_policy", "**RL (double-DQN)**"), ("always_isolate", "Always isolate"),
                       ("random_policy", "Random"), ("monitor_only", "Monitor only")):
            if k in pc:
                m = pc[k]
                L.append(f"| {lab} | {m['mean_reward']:+.2f} | {m['containment_rate']*100:.0f}% | "
                         f"{m['mean_damage']:.2f} | {m['mean_disruption']:.2f} | {m['mean_steps']:.2f} |")
        L.append("")

    if rs.get("scaling"):
        L += ["## 7. Response latency scaling", "",
              f"Target: maximum {PAPER_TARGETS['max_latency_10k_nodes_s']} s at 10,000 nodes.", "",
              "| Estate nodes | Edges | Mean (ms) | p95 (ms) | Max (ms) | Max episode (s) | Containment | Within target |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"]
        for r in rs["scaling"]:
            L.append(f"| {r['nodes']:,} | {r['edges']:,} | {r['decision_ms']['mean']:.2f} | "
                     f"{r['decision_ms']['p95']:.2f} | {r['decision_ms']['max']:.2f} | "
                     f"{r['max_episode_s']:.3f} | {r['containment_rate']*100:.0f}% | "
                     f"{'✅' if r['within_target'] else '❌'} |")
        L.append("")

    e2e = ev["end_to_end"]
    L += ["## 8. End-to-end pipeline", "",
          f"Replayed {e2e['events_replayed']:,} held-out events in chronological order; "
          f"{e2e['incidents_raised']:,} raised an incident "
          f"({e2e['incident_rate']*100:.1f}%), {e2e['autonomous_responses']:,} triggered autonomous response.", "",
          "| Stage | Mean (ms) | p95 (ms) | Max (ms) |", "| --- | ---: | ---: | ---: |"]
    for k, lab in (("detection_ms", "Detection"), ("graph_ms", "DAEG update"),
                   ("prediction_ms", "Next-target prediction"), ("retrieval_ms", "Graph-RAG retrieval"),
                   ("agents_ms", "Multi-agent analysis"), ("response_ms", "Autonomous response"),
                   ("total_ms", "**Total**")):
        s = e2e["stage_latency_ms"][k]
        L.append(f"| {lab} | {s['mean']:.2f} | {s['p95']:.2f} | {s['max']:.2f} |")
    L += ["", "**Decision distribution:** " + ", ".join(
        f"{k.replace('_', ' ').lower()} {v}" for k, v in sorted(e2e["decisions"].items(), key=lambda kv: -kv[1])
    ), "", f"**Throughput:** {e2e['throughput_events_per_s']:.0f} events/s single-threaded replay.", ""]

    if ev.get("figures"):
        L += ["## 9. Figures", ""] + [f"- `{Path(f).relative_to(Path(cfg['paths']['artifacts']).parent)}`"
                                      for f in ev["figures"]] + [""]

    path = Path(cfg["paths"]["artifacts"]).parent / "RESULTS.md"
    path.write_text("\n".join(L))
    return path


def _secs(v: float) -> str:
    """Sub-10ms results read as '0.001 s'; show them in ms instead."""
    return f"{v*1000:.2f} ms" if v < 0.01 else f"{v:.3f} s"


def _row(label: str, target: float, value: float, higher_is_better: bool) -> str:
    ok = value >= target if higher_is_better else value <= target
    return (f"| {label} | {target*100:.1f}% | {value*100:.2f}% | {'✅' if ok else '❌'} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--events", type=int, default=6000, help="held-out events to replay end-to-end")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["bench_threads"] = args.threads
    seed_everything(cfg["seed"])
    results = Path(cfg["paths"]["results"])

    ev = {
        "paper_targets": PAPER_TARGETS,
        "dataset": load_json(Path(cfg["paths"]["data"]) / "manifest.json"),
        "detection": load_json(results / "detection.json"),
        "prediction": load_json(results / "prediction.json"),
        "response": load_json(results / "response.json"),
    }
    print(f"replaying {args.events:,} held-out events end-to-end...")
    ev["end_to_end"] = end_to_end_benchmark(cfg, args.events)
    ev["figures"] = figures(cfg, ev["detection"], ev["prediction"], ev["response"])

    (results / "evaluation.json").write_text(json.dumps(ev, indent=2))
    path = write_markdown(cfg, ev)
    print(f"\nwrote {results / 'evaluation.json'}")
    print(f"wrote {path}")
    print(f"figures: {len(ev['figures'])}")


if __name__ == "__main__":
    main()
