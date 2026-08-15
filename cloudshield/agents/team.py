"""The four security-analysis agents.

Each agent has a genuinely different job and looks at a different slice of the
incident context, so their confidences are not four copies of the detector's
softmax:

  ThreatDetectionAgent   — is this real, and what is it? Reads the classifier's
                           distribution, its margin, and whether the driving
                           telemetry matches the class signature.
  ForensicAnalysisAgent  — what happened, in order? Reads the DAEG path, the
                           tactic ordering and the asset trail.
  PolicyGenerationAgent  — what guardrail was missing? Emits concrete policy
                           changes bound to the asset and the retrieved
                           technique cards.
  MitigationPlanningAgent— what do we do now, and what does it cost? Sequences
                           containment against blast radius and criticality.
"""
from __future__ import annotations

import numpy as np

from ..data.schema import BENIGN, CLASS_LABELS, CLASSES
from .base import Agent, AgentFinding, IncidentContext

# Actions the planner may select. Kept aligned with the RL action space.
ACTION_COST = {
    "monitor": 0.02, "snapshot_forensics": 0.05, "require_mfa": 0.08,
    "block_ip": 0.12, "throttle_egress": 0.20, "rotate_keys": 0.22,
    "revoke_credentials": 0.28, "revert_policy": 0.30, "scale_waf": 0.15,
    "throttle_compute": 0.24, "segment_network": 0.38, "quarantine_container": 0.42,
    "disable_iam_role": 0.45, "isolate_node": 0.55, "rebuild_asset": 0.70,
}


class ThreatDetectionAgent(Agent):
    name = "threat_detection"
    role = "threat detection analyst"
    system = (
        "You are a cloud threat-detection analyst. Judge whether a classified event is a genuine "
        "threat, using only the evidence supplied. Be conservative: say so when evidence is thin."
    )

    def _offline(self, ctx: IncidentContext) -> AgentFinding:
        probs = ctx.class_probabilities
        order = np.argsort(-probs)
        margin = float(probs[order[0]] - probs[order[1]])
        entropy = float(-(probs * np.log(probs + 1e-12)).sum() / np.log(len(probs)))

        # Does the driving telemetry belong to the families this class should move?
        expected = _expected_families(ctx.predicted_class)
        matched = [e for e in ctx.top_evidence(6) if e.family in expected]
        coherence = len(matched) / max(len(ctx.top_evidence(6)), 1)

        confidence = float(
            0.50 * ctx.detection_confidence + 0.20 * margin + 0.20 * coherence + 0.10 * (1.0 - entropy)
        )
        if ctx.stealth:
            confidence *= 0.88  # attenuated signature: less per-record certainty

        reasoning = [
            f"Classifier reports {ctx.class_label} at {ctx.detection_confidence:.1%} "
            f"with a {margin:.1%} margin over {CLASS_LABELS[order[1]]}; "
            f"distribution entropy {entropy:.2f}.",
            f"{len(matched)} of the {len(ctx.top_evidence(6))} highest-attribution features fall in the "
            f"{', '.join(sorted(expected))} telemetry families expected for {ctx.class_label}.",
        ]
        if matched:
            reasoning.append("Signature match: " + "; ".join(e.phrase() for e in matched[:3]) + ".")
        if ctx.stealth:
            reasoning.append(
                "Per-record signature is attenuated; the classification leans on the asset's "
                "temporal window and graph position rather than this row alone."
            )
        contradicting = [e for e in ctx.top_evidence(6) if e.family not in expected]
        if contradicting:
            reasoning.append(
                "Unexplained by this class: " + ", ".join(e.name for e in contradicting[:3]) + "."
            )

        verdict = ctx.class_label if confidence >= 0.5 else f"Unconfirmed ({ctx.class_label})"
        return AgentFinding(
            agent=self.name, role=self.role, verdict=verdict, confidence=_c(confidence),
            reasoning=reasoning,
            evidence={
                "margin": round(margin, 4), "entropy": round(entropy, 4),
                "signature_coherence": round(coherence, 3),
                "top_features": [e.to_dict() for e in ctx.top_evidence(5)],
            },
            recommended_actions=["snapshot_forensics"] if confidence >= 0.5 else ["monitor"],
        )


class ForensicAnalysisAgent(Agent):
    name = "forensic_analysis"
    role = "digital forensics analyst"
    system = (
        "You are a cloud forensics analyst. Reconstruct what happened in order from the supplied "
        "attack path and telemetry. Do not speculate beyond the evidence."
    )

    def _offline(self, ctx: IncidentContext) -> AgentFinding:
        path, tactics = ctx.attack_path, ctx.path_tactics
        depth = len(path)
        progression = _chain_consistency(tactics)
        dwell = 0.0
        reasoning = []

        if depth >= 2:
            chain = " → ".join(f"{CLASS_LABELS[t]} on asset #{n}" for n, t in zip(path, tactics))
            reasoning.append(f"Reconstructed {depth}-stage sequence: {chain}.")
            reasoning.append(
                f"Tactic ordering is {'consistent with' if progression >= 0.5 else 'only partly consistent with'} "
                f"a standard intrusion chain (ordering score {progression:.2f})."
            )
        else:
            reasoning.append(
                f"Single-asset activity on {ctx.asset.asset_type} #{ctx.asset.node_id}; "
                "no multi-stage movement reconstructed yet."
            )

        reasoning.append(
            f"Entry surface: {ctx.asset.asset_type} with internet exposure {ctx.asset.exposure:.2f} "
            f"and {ctx.asset.degree} adjacent assets, "
            f"predominantly {', '.join(f'{k} ({v})' for k, v in list(ctx.asset.neighbour_types.items())[:3])}."
        )
        reasoning.append(
            f"Containment scope: {ctx.compromised_assets} implicated assets, "
            f"{ctx.blast_radius} assets within one hop of the path."
        )
        if ctx.campaign_recall.get("support"):
            reasoning.append(
                f"{ctx.campaign_recall['support']} comparable historical campaigns moved from this "
                f"position, most often to {_first_asset(ctx.campaign_recall)}."
            )

        # Confidence reflects how much reconstructed structure exists.
        confidence = float(
            0.30 + 0.22 * min(depth / 4.0, 1.0) + 0.24 * progression
            + 0.14 * min(ctx.compromised_assets / 6.0, 1.0) + 0.10 * ctx.detection_confidence
        )
        verdict = (
            f"{depth}-stage campaign in progress" if depth >= 2
            else "Isolated event, no confirmed campaign"
        )
        return AgentFinding(
            agent=self.name, role=self.role, verdict=verdict, confidence=_c(confidence),
            reasoning=reasoning,
            evidence={
                "path_length": depth, "path": path,
                "tactic_sequence": [CLASS_LABELS[t] for t in tactics],
                "chain_consistency": round(progression, 3),
                "blast_radius": ctx.blast_radius, "dwell_seconds": dwell,
            },
            recommended_actions=["snapshot_forensics"] + (["segment_network"] if depth >= 3 else []),
        )


class PolicyGenerationAgent(Agent):
    name = "policy_generation"
    role = "cloud security policy engineer"
    system = (
        "You are a cloud security policy engineer. Propose concrete, minimal guardrails that would "
        "have prevented the observed activity. Reference the specific asset and permission."
    )

    consumes_peers = True

    def _offline(self, ctx: IncidentContext, peers: list[AgentFinding] | None = None) -> AgentFinding:
        peers = peers or []
        cards = ctx.retrieved_techniques
        policies: list[dict] = []
        for card in cards[:3]:
            for m in card.get("mitigations", [])[:2]:
                policies.append({
                    "control": m,
                    "derived_from": f"{card['technique_id']} {card['name']}",
                    "scope": f"{ctx.asset.asset_type}#{ctx.asset.node_id}",
                })
        policies.extend(_asset_scoped_policies(ctx))

        reasoning = [
            f"Retrieved {len(cards)} technique cards matching {ctx.class_label} on a "
            f"{ctx.asset.asset_type}; "
            + ", ".join(f"{c['technique_id']} ({c['name']})" for c in cards[:3]) + ".",
            f"Proposing {len(policies)} guardrails scoped to the affected asset and its "
            f"{ctx.asset.degree}-asset neighbourhood rather than estate-wide, to keep blast "
            "radius of the control itself small.",
        ]
        if ctx.predicted_moves:
            m = ctx.predicted_moves[0]
            reasoning.append(
                f"Pre-emptive scope extended to the predicted next target "
                f"({m.asset_type} #{m.node_id}, criticality {m.criticality:.2f}) via its {m.edge_type} edge."
            )

        # Guardrails are only worth writing if the finding held up upstream: a
        # policy change is permanent, so it defers to the assessment phase.
        detection = _peer(peers, "threat_detection")
        forensic = _peer(peers, "forensic_analysis")
        support = np.mean([p.confidence for p in peers]) if peers else ctx.detection_confidence
        if detection and detection.confidence < 0.4:
            reasoning.append(
                f"Threat detection reports only {detection.confidence:.2f} confidence "
                f"({detection.verdict}); proposing guardrails for review rather than enforcement."
            )
        if forensic and forensic.confidence >= 0.6:
            reasoning.append(
                f"Forensics confirms {forensic.verdict.lower()}; scoping controls to the whole "
                "reconstructed path, not just the triggering asset."
            )

        coverage = min(len(policies) / 5.0, 1.0)
        confidence = float(0.28 + 0.30 * coverage + 0.16 * min(len(cards) / 3.0, 1.0)
                           + 0.26 * float(support))
        return AgentFinding(
            agent=self.name, role=self.role,
            verdict=f"{len(policies)} guardrails proposed", confidence=_c(confidence),
            reasoning=reasoning,
            evidence={"policies": policies, "techniques": [c["technique_id"] for c in cards],
                      "peer_support": round(float(support), 3)},
            recommended_actions=_dedupe(
                [a for c in cards[:2] for a in c.get("response_actions", [])[:2]]
            ),
        )


class MitigationPlanningAgent(Agent):
    name = "mitigation_planning"
    role = "incident response planner"
    system = (
        "You are an incident response planner. Sequence containment actions, weighing severity and "
        "blast radius against operational disruption. Prefer the least disruptive effective action."
    )

    consumes_peers = True

    def _offline(self, ctx: IncidentContext, peers: list[AgentFinding] | None = None) -> AgentFinding:
        peers = peers or []
        candidates = _dedupe(
            [a for c in ctx.retrieved_techniques[:3] for a in c.get("response_actions", [])]
        ) or ["isolate_node", "snapshot_forensics"]
        # Fold in what the earlier agents actually asked for.
        candidates = _dedupe(candidates + [a for p in peers for a in p.recommended_actions])

        detection = _peer(peers, "threat_detection")
        forensic = _peer(peers, "forensic_analysis")
        # Urgency is scaled by how well the finding is corroborated: acting hard
        # on an uncorroborated detection is how automation causes outages.
        corroboration = float(np.mean([p.confidence for p in peers])) if peers else 1.0
        urgency = float(0.55 * ctx.severity + 0.25 * ctx.asset.criticality
                        + 0.20 * min(ctx.blast_radius / 400.0, 1.0))
        urgency *= 0.55 + 0.45 * corroboration
        plan = []
        for action in candidates[:4]:
            cost = ACTION_COST.get(action, 0.3)
            # Take an action when its expected damage reduction beats its disruption.
            benefit = urgency * (0.35 + 0.65 * min(cost * 2.0, 1.0))
            plan.append({
                "action": action,
                "disruption_cost": round(cost, 3),
                "expected_benefit": round(benefit, 3),
                "recommended": benefit > cost,
                "target": f"{ctx.asset.asset_type}#{ctx.asset.node_id}",
            })
        plan.sort(key=lambda p: p["expected_benefit"] - p["disruption_cost"], reverse=True)
        selected = [p["action"] for p in plan if p["recommended"]] or ["snapshot_forensics"]

        reasoning = [
            f"Urgency {urgency:.2f} from severity {ctx.severity:.2f}, asset criticality "
            f"{ctx.asset.criticality:.2f} and a {ctx.blast_radius}-asset blast radius, "
            f"scaled by {corroboration:.2f} peer corroboration.",]
        if detection and forensic:
            reasoning.append(
                f"Assessment phase: detection {detection.confidence:.2f} ({detection.verdict}), "
                f"forensics {forensic.confidence:.2f} ({forensic.verdict})."
                + (" Weak corroboration — favouring reversible containment."
                   if corroboration < 0.5 else "")
            )
        reasoning += [
            "Plan ordered by net benefit: "
            + "; ".join(f"{p['action']} (benefit {p['expected_benefit']:.2f} vs cost {p['disruption_cost']:.2f})"
                        for p in plan[:3]) + ".",
        ]
        if ctx.predicted_moves:
            m = ctx.predicted_moves[0]
            reasoning.append(
                f"Recommend pre-positioning containment on the predicted next target "
                f"{m.asset_type} #{m.node_id} (p={m.probability:.2f}) to cut the path before it is taken."
            )
        if ctx.asset.criticality > 0.85:
            reasoning.append(
                f"Asset criticality {ctx.asset.criticality:.2f} is in the top tier; disruptive "
                "containment requires the higher confidence bar before autonomous execution."
            )

        confidence = float(0.30 + 0.40 * urgency + 0.20 * min(len(selected) / 3.0, 1.0)
                           + 0.10 * ctx.detection_confidence)
        return AgentFinding(
            agent=self.name, role=self.role,
            verdict=f"Execute: {', '.join(selected[:3])}", confidence=_c(confidence),
            reasoning=reasoning,
            evidence={"plan": plan, "urgency": round(urgency, 3),
                      "peer_corroboration": round(corroboration, 3)},
            recommended_actions=selected,
        )


# Phase 1 assesses what happened; phase 2 decides what to do about it and is
# handed phase 1's findings, so the response is conditioned on how well the
# detection was corroborated rather than on the classifier alone.
ASSESSMENT_AGENTS = (ThreatDetectionAgent, ForensicAnalysisAgent)
RESPONSE_AGENTS = (PolicyGenerationAgent, MitigationPlanningAgent)
AGENT_CLASSES = ASSESSMENT_AGENTS + RESPONSE_AGENTS


# --- helpers ---------------------------------------------------------------
_CLASS_FAMILIES = {
    1: {"identity", "control_plane"},
    2: {"iam", "control_plane"},
    3: {"network", "compute", "control_plane"},
    4: {"storage", "network"},
    5: {"compute"},
    6: {"control_plane", "network", "compute"},
    7: {"persistence", "iam"},
}


def _expected_families(cls: int) -> set[str]:
    return _CLASS_FAMILIES.get(cls, {"identity", "iam", "network", "compute", "storage", "persistence", "control_plane"})


def _chain_consistency(tactics: list[int]) -> float:
    """How well the observed tactic order follows a standard intrusion chain."""
    from ..data.schema import CAMPAIGN_CHAIN

    if len(tactics) < 2:
        return 0.0
    rank = {t: i for i, t in enumerate(CAMPAIGN_CHAIN)}
    seq = [rank.get(t) for t in tactics if rank.get(t) is not None]
    if len(seq) < 2:
        return 0.0
    ok = sum(1 for a, b in zip(seq, seq[1:]) if b >= a)
    return ok / (len(seq) - 1)


def _asset_scoped_policies(ctx: IncidentContext) -> list[dict]:
    a = ctx.asset
    out = []
    if a.exposure > 0.5:
        out.append({"control": f"Place {a.asset_type}#{a.node_id} behind an authenticated ingress "
                               f"and remove direct public reachability (exposure {a.exposure:.2f}).",
                    "derived_from": "asset posture", "scope": f"{a.asset_type}#{a.node_id}"})
    if a.criticality > 0.85:
        out.append({"control": f"Require break-glass approval for any principal writing to "
                               f"{a.asset_type}#{a.node_id} (criticality {a.criticality:.2f}).",
                    "derived_from": "asset posture", "scope": f"{a.asset_type}#{a.node_id}"})
    if a.degree > 40:
        out.append({"control": f"Segment {a.asset_type}#{a.node_id}: {a.degree} adjacencies make it a "
                               "lateral-movement hub.", "derived_from": "topology",
                    "scope": f"{a.asset_type}#{a.node_id}"})
    return out


def _first_asset(recall: dict) -> str:
    assets = recall.get("likely_next_assets") or []
    if not assets:
        return "an adjacent asset"
    return f"{assets[0]['asset_type']} ({assets[0]['probability']:.0%})"


def _peer(peers: list[AgentFinding], name: str) -> AgentFinding | None:
    return next((p for p in peers if p.agent == name), None)


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _c(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))
