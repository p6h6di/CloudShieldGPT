"""Shared context and contract for the four security-analysis agents."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..data.schema import CLASS_LABELS, CLASSES, FEATURES, NODE_TYPE_NAMES


@dataclass
class FeatureEvidence:
    """One telemetry feature that materially drove the detection."""

    name: str
    value: float
    z_score: float
    attribution: float
    family: str
    unit: str
    description: str

    def phrase(self) -> str:
        direction = "elevated" if self.z_score > 0 else "suppressed"
        return f"{self.name} {direction} at {self.value:,.2f} {self.unit} ({self.z_score:+.1f}σ)"

    def to_dict(self) -> dict:
        return {
            "feature": self.name, "value": round(self.value, 4),
            "z_score": round(self.z_score, 2), "attribution": round(self.attribution, 4),
            "family": self.family, "unit": self.unit, "description": self.description,
        }


@dataclass
class AssetInfo:
    node_id: int
    asset_type: str
    tier: int
    criticality: float
    exposure: float
    degree: int
    neighbour_types: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id, "asset_type": self.asset_type, "tier": self.tier,
            "criticality": round(self.criticality, 3), "exposure": round(self.exposure, 3),
            "degree": self.degree, "neighbour_types": self.neighbour_types,
        }


@dataclass
class PredictedMove:
    node_id: int
    asset_type: str
    probability: float
    criticality: float
    edge_type: str

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id, "asset_type": self.asset_type,
            "probability": round(self.probability, 4),
            "criticality": round(self.criticality, 3), "edge_type": self.edge_type,
        }


@dataclass
class IncidentContext:
    """Everything the agents reason over. Every field is produced by a model or
    a retriever — agents never invent facts, they interpret these."""

    incident_id: str
    timestamp: float
    asset: AssetInfo
    predicted_class: int
    class_probabilities: np.ndarray
    detection_confidence: float
    evidence: list[FeatureEvidence]
    severity: float
    attack_path: list[int]
    path_tactics: list[int]
    blast_radius: int
    compromised_assets: int
    predicted_moves: list[PredictedMove]
    next_tactics: list[dict]
    retrieved_techniques: list[dict]
    campaign_recall: dict
    stealth: bool = False
    true_class: int | None = None

    @property
    def class_label(self) -> str:
        return CLASS_LABELS[self.predicted_class]

    @property
    def class_meta(self):
        return CLASSES[self.predicted_class]

    def top_evidence(self, k: int = 5) -> list[FeatureEvidence]:
        return self.evidence[:k]

    def to_dict(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "timestamp": self.timestamp,
            "asset": self.asset.to_dict(),
            "predicted_class": self.class_label,
            "detection_confidence": round(self.detection_confidence, 4),
            "class_probabilities": {
                CLASS_LABELS[i]: round(float(p), 4)
                for i, p in enumerate(self.class_probabilities) if p >= 0.005
            },
            "severity": round(self.severity, 3),
            "evidence": [e.to_dict() for e in self.evidence],
            "attack_path": self.attack_path,
            "path_tactics": [CLASS_LABELS[t] for t in self.path_tactics],
            "blast_radius": self.blast_radius,
            "compromised_assets": self.compromised_assets,
            "predicted_moves": [m.to_dict() for m in self.predicted_moves],
            "next_tactics": self.next_tactics,
            "retrieved_techniques": self.retrieved_techniques,
            "campaign_recall": self.campaign_recall,
            "stealth": self.stealth,
        }

    def brief(self) -> str:
        """Compact textual rendering handed to an LLM backend."""
        lines = [
            f"Incident {self.incident_id} at t={self.timestamp:.0f}",
            f"Asset: {self.asset.asset_type} #{self.asset.node_id} "
            f"(tier {self.asset.tier}, criticality {self.asset.criticality:.2f}, "
            f"internet exposure {self.asset.exposure:.2f}, {self.asset.degree} connections)",
            f"Detector: {self.class_label} at {self.detection_confidence:.1%} confidence "
            f"({self.class_meta.attck})",
            f"Estate severity {self.severity:.2f}; {self.compromised_assets} assets implicated; "
            f"blast radius {self.blast_radius} assets.",
            "Driving telemetry:",
        ]
        lines += [f"  - {e.phrase()} — {e.description}" for e in self.top_evidence()]
        if self.attack_path:
            chain = " -> ".join(
                f"{CLASS_LABELS[t]}@{n}" for n, t in zip(self.attack_path, self.path_tactics)
            )
            lines.append(f"Reconstructed attack path: {chain}")
        if self.predicted_moves:
            lines.append("Predicted next targets:")
            lines += [
                f"  - {m.asset_type} #{m.node_id} p={m.probability:.2f} "
                f"(criticality {m.criticality:.2f}, via {m.edge_type})"
                for m in self.predicted_moves[:3]
            ]
        if self.next_tactics:
            lines.append(
                "Historically likely next tactics: "
                + ", ".join(f"{t['tactic']} ({t['probability']:.0%})" for t in self.next_tactics[:3])
            )
        if self.retrieved_techniques:
            lines.append("Retrieved techniques:")
            lines += [
                f"  - {t['technique_id']} {t['name']}: {t['detection']}"
                for t in self.retrieved_techniques[:3]
            ]
        return "\n".join(lines)


@dataclass
class AgentFinding:
    agent: str
    role: str
    verdict: str
    confidence: float
    reasoning: list[str]
    evidence: dict[str, Any] = field(default_factory=dict)
    recommended_actions: list[str] = field(default_factory=list)
    backend: str = "offline"

    def to_dict(self) -> dict:
        return {
            "agent": self.agent, "role": self.role, "verdict": self.verdict,
            "confidence": round(self.confidence, 4), "reasoning": self.reasoning,
            "evidence": self.evidence, "recommended_actions": self.recommended_actions,
            "backend": self.backend,
        }


class Agent:
    """Base class. Subclasses implement `_offline` (deterministic composition
    over model outputs) and optionally `_prompt` (for the Claude backend)."""

    name = "agent"
    role = "generic"
    system = "You are a cloud security analyst."

    def __init__(self, backend) -> None:
        self.backend = backend

    # Agents in the second phase receive the first phase's findings; see
    # AgentOrchestrator for the phase split.
    consumes_peers: bool = False

    def analyse(self, ctx: IncidentContext, peers: list["AgentFinding"] | None = None) -> AgentFinding:
        peers = peers or []
        finding = self._offline(ctx, peers) if self.consumes_peers else self._offline(ctx)
        if not self.backend.is_llm:
            return finding
        try:
            resp = self.backend.complete(self.system, self._prompt(ctx, peers), self._schema())
            payload = resp.payload
            if payload:
                finding = AgentFinding(
                    agent=self.name,
                    role=self.role,
                    verdict=str(payload.get("verdict", finding.verdict)),
                    confidence=_clamp(payload.get("confidence", finding.confidence)),
                    reasoning=[str(r) for r in payload.get("reasoning", finding.reasoning)][:6],
                    evidence=finding.evidence | {"llm": payload.get("evidence", {})},
                    recommended_actions=[str(a) for a in payload.get("recommended_actions", finding.recommended_actions)][:6],
                    backend=resp.backend,
                )
        except Exception as exc:  # pragma: no cover - degrade to deterministic path
            finding.reasoning.append(f"(LLM backend unavailable, deterministic analysis used: {exc})")
        return finding

    # --- to implement ------------------------------------------------------
    def _offline(self, ctx: IncidentContext, peers: list["AgentFinding"] | None = None) -> AgentFinding:
        raise NotImplementedError

    def _prompt(self, ctx: IncidentContext, peers: list["AgentFinding"] | None = None) -> str:
        text = ctx.brief()
        if peers:
            text += "\n\nColleagues have already reported:\n" + "\n".join(
                f"  [{p.agent}] {p.verdict} (confidence {p.confidence:.2f}): {p.reasoning[0] if p.reasoning else ''}"
                for p in peers
            )
        return text + f"\n\nActing as the {self.role}, analyse this incident."

    def _schema(self) -> dict:
        return {
            "verdict": "<short conclusion>",
            "confidence": 0.0,
            "reasoning": ["<step>"],
            "recommended_actions": ["<action>"],
        }


def _clamp(x, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        return float(min(max(float(x), lo), hi))
    except (TypeError, ValueError):
        return 0.5


def build_asset_info(graph, node: int) -> AssetInfo:
    nbrs = graph.neighbours(node)
    types: dict[str, int] = {}
    if nbrs.size:
        vals, counts = np.unique(graph.node_type[nbrs], return_counts=True)
        order = np.argsort(-counts)[:4]
        types = {NODE_TYPE_NAMES[int(vals[i])]: int(counts[i]) for i in order}
    return AssetInfo(
        node_id=int(node),
        asset_type=NODE_TYPE_NAMES[int(graph.node_type[node])],
        tier=int(graph.node_tier[node]),
        criticality=float(graph.criticality[node]),
        exposure=float(graph.exposure[node]),
        degree=int(graph.degree(node)),
        neighbour_types=types,
    )


def build_evidence(
    x_scaled: np.ndarray, x_raw: np.ndarray, attribution: np.ndarray, k: int = 6
) -> list[FeatureEvidence]:
    order = np.argsort(-np.abs(attribution))[:k]
    return [
        FeatureEvidence(
            name=FEATURES[i].name,
            value=float(x_raw[i]),
            z_score=float(x_scaled[i]),
            attribution=float(attribution[i]),
            family=FEATURES[i].family,
            unit=FEATURES[i].unit,
            description=FEATURES[i].description,
        )
        for i in order
    ]
