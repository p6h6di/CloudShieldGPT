"""Explainable incident reports.

Every claim in a report traces to a value some component produced: the class
distribution comes from the detector, the evidence rows from gradient
attribution, the path from the DAEG, the next-move from the GNN, the technique
references from the retriever, the reasoning from the agents, and the action
from the RL policy's Q-values. Nothing is narrated that is not backed by one of
those, which is what makes the report auditable after the fact.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from ..data.schema import CLASS_LABELS
from ..pipeline import Incident

SEVERITY_BANDS = ((0.85, "CRITICAL"), (0.70, "HIGH"), (0.45, "MEDIUM"), (0.0, "LOW"))


def severity_band(sev: float) -> str:
    for threshold, name in SEVERITY_BANDS:
        if sev >= threshold:
            return name
    return "LOW"


def build_report(incident: Incident, epoch_offset: float = 1_767_225_600.0) -> dict:
    ctx, dec = incident.context, incident.decision
    ts = datetime.fromtimestamp(epoch_offset + ctx.timestamp, tz=timezone.utc)

    report = {
        "incident_id": ctx.incident_id,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
        "event_time": ts.isoformat(timespec="seconds"),
        "severity": round(ctx.severity, 3),
        "severity_band": severity_band(ctx.severity),
        "threat_class": ctx.class_label,
        "attck_reference": ctx.class_meta.attck,
        "tactic": ctx.class_meta.tactic,
        "decision": dec.decision if dec else "NOT_ANALYSED",
        "autonomous": bool(dec.autonomous) if dec else False,
        "fused_confidence": round(dec.fused_confidence, 4) if dec else None,
        "detection_confidence": round(ctx.detection_confidence, 4),
        "summary": _summary(incident),
        "affected_asset": ctx.asset.to_dict(),
        "class_distribution": {
            CLASS_LABELS[i]: round(float(p), 4)
            for i, p in enumerate(ctx.class_probabilities) if p >= 0.005
        },
        "evidence": [e.to_dict() for e in ctx.evidence],
        "attack_path": {
            "assets": ctx.attack_path,
            "tactics": [CLASS_LABELS[t] for t in ctx.path_tactics],
            "length": len(ctx.attack_path),
            "blast_radius": ctx.blast_radius,
            "compromised_assets": ctx.compromised_assets,
        },
        "prediction": {
            "next_targets": [m.to_dict() for m in ctx.predicted_moves],
            "likely_next_tactics": ctx.next_tactics,
            "historical_support": ctx.campaign_recall.get("support", 0),
        },
        "agent_analysis": [f.to_dict() for f in dec.findings] if dec else [],
        "consensus": dec.consensus_detail if dec else {},
        "decision_rationale": dec.rationale if dec else [],
        "recommended_actions": dec.actions if dec else [],
        "autonomous_response": incident.response,
        "references": [
            {"technique_id": t["technique_id"], "name": t["name"], "tactic": t["tactic"],
             "mitigations": t["mitigations"]}
            for t in ctx.retrieved_techniques
        ],
        "latency": incident.timings.to_dict(),
        "analysis_backend": dec.backend if dec else None,
        "stealth_record": ctx.stealth,
    }
    return report


def _summary(incident: Incident) -> str:
    ctx, dec = incident.context, incident.decision
    top = ctx.top_evidence(2)
    drivers = " and ".join(e.phrase() for e in top) if top else "anomalous telemetry"
    band = severity_band(ctx.severity)

    parts = [
        f"{band}-severity {ctx.class_label} detected on {ctx.asset.asset_type} "
        f"#{ctx.asset.node_id} (criticality {ctx.asset.criticality:.2f}) at "
        f"{ctx.detection_confidence:.0%} classifier confidence, driven by {drivers}."
    ]
    if len(ctx.attack_path) > 1:
        parts.append(
            f"The event is the latest stage of a {len(ctx.attack_path)}-asset chain "
            f"({' → '.join(CLASS_LABELS[t] for t in ctx.path_tactics)}) with "
            f"{ctx.blast_radius} assets within one hop."
        )
    if ctx.predicted_moves:
        m = ctx.predicted_moves[0]
        parts.append(
            f"The predictor expects the next move to {m.asset_type} #{m.node_id} "
            f"(p={m.probability:.2f}, criticality {m.criticality:.2f})."
        )
    if dec:
        if dec.autonomous and incident.response:
            parts.append(
                f"Autonomous response executed: {incident.response['action']} "
                f"(fused agent confidence {dec.fused_confidence:.2f})."
            )
        else:
            parts.append(
                f"Decision: {dec.decision} at fused agent confidence {dec.fused_confidence:.2f}; "
                f"recommended actions {', '.join(dec.actions[:3]) or 'none'}."
            )
    return " ".join(parts)


def to_markdown(report: dict) -> str:
    r = report
    lines = [
        f"# Incident {r['incident_id']} — {r['threat_class']}",
        "",
        f"**Severity:** {r['severity_band']} ({r['severity']:.2f}) &nbsp;|&nbsp; "
        f"**Decision:** {r['decision']} &nbsp;|&nbsp; "
        f"**Autonomous:** {'yes' if r['autonomous'] else 'no'}",
        f"**Event time:** {r['event_time']} &nbsp;|&nbsp; "
        f"**ATT&CK:** {r['attck_reference']} ({r['tactic']})",
        "",
        "## Summary",
        "",
        r["summary"],
        "",
        "## Affected asset",
        "",
    ]
    a = r["affected_asset"]
    lines += [
        f"| Field | Value |", "| --- | --- |",
        f"| Asset | `{a['asset_type']}#{a['node_id']}` |",
        f"| Tier | {a['tier']} |",
        f"| Criticality | {a['criticality']:.2f} |",
        f"| Internet exposure | {a['exposure']:.2f} |",
        f"| Adjacent assets | {a['degree']} |",
        "",
        "## Detection evidence",
        "",
        "Attribution is gradient × input on the detector's record branch.",
        "",
        "| Feature | Value | Deviation | Attribution | Meaning |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for e in r["evidence"][:6]:
        lines.append(
            f"| `{e['feature']}` | {e['value']:,.2f} {e['unit']} | {e['z_score']:+.1f}σ | "
            f"{e['attribution']:+.3f} | {e['description']} |"
        )

    lines += ["", "**Class distribution:** " + ", ".join(
        f"{k} {v:.1%}" for k, v in sorted(r["class_distribution"].items(), key=lambda kv: -kv[1])
    ), ""]

    p = r["attack_path"]
    lines += ["## Attack path (DAEG)", ""]
    if p["length"] > 1:
        chain = " → ".join(f"`{n}` ({t})" for n, t in zip(p["assets"], p["tactics"]))
        lines.append(chain)
    else:
        lines.append(f"Single asset `{p['assets'][0] if p['assets'] else '-'}`; no multi-stage chain reconstructed.")
    lines += ["", f"Blast radius: **{p['blast_radius']}** assets · "
                  f"Implicated assets: **{p['compromised_assets']}**", ""]

    pr = r["prediction"]
    lines += ["## Predicted next move", ""]
    if pr["next_targets"]:
        lines += ["| Target | Type | Probability | Criticality | Via |", "| --- | --- | ---: | ---: | --- |"]
        for m in pr["next_targets"]:
            lines.append(f"| `{m['node_id']}` | {m['asset_type']} | {m['probability']:.1%} | "
                         f"{m['criticality']:.2f} | `{m['edge_type']}` |")
    else:
        lines.append("No reachable candidates from this asset.")
    if pr["likely_next_tactics"]:
        lines += ["", "Historically likely next tactics: " + ", ".join(
            f"{t['tactic']} ({t['probability']:.0%})" for t in pr["likely_next_tactics"]
        ) + f" (from {pr['historical_support']} comparable campaigns)."]

    lines += ["", "## Multi-agent analysis", ""]
    for f in r["agent_analysis"]:
        lines += [
            f"### {f['agent'].replace('_', ' ').title()} — {f['verdict']}",
            f"*Confidence {f['confidence']:.2f} · backend `{f['backend']}`*",
            "",
        ]
        lines += [f"- {step}" for step in f["reasoning"]]
        if f["recommended_actions"]:
            lines.append(f"- **Recommends:** {', '.join(f['recommended_actions'])}")
        lines.append("")

    c = r["consensus"]
    if c:
        lines += [
            "## Consensus", "",
            f"Weighted confidence {c.get('weighted_confidence', 0):.3f} with adjustment "
            f"{c.get('adjustment', 0):+.3f} → **{r['fused_confidence']:.3f}**.", "",
            "| Agent | Confidence | Weight |", "| --- | ---: | ---: |",
        ]
        for agent, conf in c.get("per_agent", {}).items():
            lines.append(f"| {agent} | {conf:.3f} | {c.get('weights', {}).get(agent, 0):.2f} |")
        lines.append("")

    lines += ["## Decision", ""]
    lines += [f"- {step}" for step in r["decision_rationale"]]
    lines += ["", f"**Recommended actions:** {', '.join(r['recommended_actions']) or 'none'}", ""]

    if r.get("autonomous_response"):
        resp = r["autonomous_response"]
        lines += [
            "### Autonomous response executed", "",
            f"- **Action:** `{resp['action']}` on asset `{resp['target_node']}`",
            f"- **Policy confidence:** {resp['confidence']:.2f}",
            f"- **Expected containment:** {resp['expected_containment']:.0%}",
            f"- **Disruption cost:** {resp['disruption_cost']:.2f}",
            f"- {resp['rationale']}", "",
        ]

    if r["references"]:
        lines += ["## References", ""]
        for ref in r["references"]:
            lines.append(f"- **{ref['technique_id']} {ref['name']}** ({ref['tactic']})")
            lines += [f"  - {m}" for m in ref["mitigations"][:2]]
        lines.append("")

    lat = r["latency"]
    lines += [
        "## Pipeline latency", "",
        "| Stage | ms |", "| --- | ---: |",
        f"| Detection | {lat['detection_ms']:.2f} |",
        f"| Graph update | {lat['graph_ms']:.2f} |",
        f"| Next-step prediction | {lat['prediction_ms']:.2f} |",
        f"| Graph-RAG retrieval | {lat['retrieval_ms']:.2f} |",
        f"| Multi-agent analysis | {lat['agents_ms']:.2f} |",
        f"| Autonomous response | {lat['response_ms']:.2f} |",
        f"| **Total** | **{lat['total_ms']:.2f}** |",
        "",
        f"*Analysis backend: `{r['analysis_backend']}`.*",
    ]
    return "\n".join(lines)


def save_report(report: dict, path, also_markdown: bool = True) -> None:
    from pathlib import Path

    path = Path(path)
    path.write_text(json.dumps(report, indent=2))
    if also_markdown:
        path.with_suffix(".md").write_text(to_markdown(report))
