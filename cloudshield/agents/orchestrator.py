"""Multi-agent orchestration and confidence fusion.

The four agents run over the same incident context and return independent
findings. This module combines them into one decision:

  fused confidence = Σ wᵢ · cᵢ  (weights from config, normalised)

modulated by two collaboration signals that a plain average would miss:

  agreement  — do the agents that assert a threat agree it is a threat? Full
               agreement nudges confidence up, a split nudges it down.
  corroboration — the detection agent's per-record verdict is discounted when
               the forensic agent found no supporting structure, which is what
               stops a single loud row from triggering autonomous action.

The decision ladder is deliberately conservative: autonomous response requires
*both* high fused confidence and high severity, and is withheld from
top-criticality assets unless confidence clears a stricter bar.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .base import AgentFinding, IncidentContext
from .llm import make_backend
from .team import ACTION_COST, ASSESSMENT_AGENTS, RESPONSE_AGENTS

DECISIONS = ("MONITOR", "ANALYST_REVIEW", "ANALYST_ESCALATION", "AUTONOMOUS_RESPONSE")
CRITICAL_ASSET_BAR = 0.88


@dataclass
class SecurityDecision:
    incident_id: str
    decision: str
    threat_class: str
    fused_confidence: float
    severity: float
    agreement: float
    findings: list[AgentFinding]
    actions: list[str]
    rationale: list[str]
    autonomous: bool
    latency_ms: float
    backend: str
    consensus_detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "decision": self.decision,
            "threat_class": self.threat_class,
            "fused_confidence": round(self.fused_confidence, 4),
            "severity": round(self.severity, 4),
            "agreement": round(self.agreement, 4),
            "autonomous": self.autonomous,
            "actions": self.actions,
            "rationale": self.rationale,
            "latency_ms": round(self.latency_ms, 2),
            "backend": self.backend,
            "consensus": self.consensus_detail,
            "findings": [f.to_dict() for f in self.findings],
        }


class AgentOrchestrator:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        a = cfg["agents"]
        self.backend = make_backend(cfg)
        self.assessment = [cls(self.backend) for cls in ASSESSMENT_AGENTS]
        self.response = [cls(self.backend) for cls in RESPONSE_AGENTS]
        self.agents = self.assessment + self.response
        raw = dict(a["confidence_weights"])
        total = sum(raw.values()) or 1.0
        self.weights = {k: v / total for k, v in raw.items()}
        self.escalation_threshold = float(a["escalation_threshold"])
        self.severity_threshold = float(a["severity_threshold"])

    def analyse(self, ctx: IncidentContext) -> SecurityDecision:
        t0 = time.perf_counter()
        # Metered backends (the Gemini free tier) grant a whole incident or
        # none of it, so a report is never half model-written and half
        # heuristic. A refusal is not an error: every agent falls back to its
        # deterministic composition and says so in its provenance.
        self.backend.begin_incident(len(self.agents))
        # Two-phase collaboration: assess, then respond in light of the assessment.
        # The phase boundary is a real dependency; within a phase the agents are
        # independent, so an LLM backend runs them concurrently — four sequential
        # round trips would otherwise dominate the incident's latency.
        assessment = self._run(self.assessment, ctx)
        response = self._run(self.response, ctx, peers=assessment)
        findings = assessment + response
        by_name = {f.agent: f for f in findings}

        weighted = sum(self.weights.get(f.agent, 0.0) * f.confidence for f in findings)
        asserting = [f for f in findings if f.confidence >= 0.5]
        agreement = len(asserting) / len(findings)

        # Collaboration adjustments
        adjustment = 0.0
        rationale = []
        if agreement == 1.0:
            adjustment += 0.05
            rationale.append(
                "Both assessment agents and both response agents support the finding (+0.05)."
            )
        elif agreement <= 0.5:
            adjustment -= 0.07
            rationale.append(
                f"Only {len(asserting)} of 4 agents support the finding; confidence discounted (-0.07)."
            )

        det, forensic = by_name.get("threat_detection"), by_name.get("forensic_analysis")
        if det and forensic and det.confidence >= 0.65 and forensic.confidence < 0.45:
            adjustment -= 0.06
            rationale.append(
                "Detection is confident but forensics found no corroborating campaign structure; "
                "single-record evidence alone does not justify autonomous action (-0.06)."
            )

        fused = float(np.clip(weighted + adjustment, 0.0, 1.0))

        actions = self._merge_actions(findings)
        decision, autonomous, ladder = self._decide(fused, ctx, actions)
        rationale = ladder + rationale

        return SecurityDecision(
            incident_id=ctx.incident_id,
            decision=decision,
            threat_class=ctx.class_label,
            fused_confidence=fused,
            severity=ctx.severity,
            agreement=agreement,
            findings=findings,
            actions=actions,
            rationale=rationale,
            autonomous=autonomous,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            # What actually produced these findings, not what was configured:
            # "gemini", "offline", or "gemini/offline" when quota ran out
            # partway through the incident.
            backend="/".join(sorted({f.backend for f in findings})),
            consensus_detail={
                "weighted_confidence": round(weighted, 4),
                "adjustment": round(adjustment, 4),
                "per_agent": {f.agent: round(f.confidence, 4) for f in findings},
                "weights": {k: round(v, 3) for k, v in self.weights.items()},
                "agents_asserting": [f.agent for f in asserting],
                "phases": {
                    "assessment": [f.agent for f in assessment],
                    "response": [f.agent for f in response],
                },
            },
        )

    def _run(
        self,
        agents: list,
        ctx: IncidentContext,
        peers: list[AgentFinding] | None = None,
    ) -> list[AgentFinding]:
        """Run one phase. Sequential for the deterministic backend (it costs
        about a millisecond and stays reproducible), concurrent for an LLM."""
        if len(agents) < 2 or not self.backend.is_llm:
            return [a.analyse(ctx, peers=peers) if a.consumes_peers else a.analyse(ctx)
                    for a in agents]
        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            futures = [
                pool.submit(a.analyse, ctx, peers) if a.consumes_peers
                else pool.submit(a.analyse, ctx)
                for a in agents
            ]
            return [f.result() for f in futures]

    def _merge_actions(self, findings: list[AgentFinding]) -> list[str]:
        """Union of recommended actions, ordered by how many agents asked for
        them and then by ascending disruption."""
        votes: dict[str, float] = {}
        for f in findings:
            w = self.weights.get(f.agent, 0.25) * f.confidence
            for action in f.recommended_actions:
                votes[action] = votes.get(action, 0.0) + w
        return [a for a, _ in sorted(votes.items(), key=lambda kv: (-kv[1], ACTION_COST.get(kv[0], 0.3)))]

    def _decide(self, fused: float, ctx: IncidentContext, actions: list[str]) -> tuple[str, bool, list[str]]:
        bar = self.escalation_threshold
        notes = []
        if ctx.asset.criticality >= CRITICAL_ASSET_BAR:
            bar = max(bar, CRITICAL_ASSET_BAR)
            notes.append(
                f"Asset criticality {ctx.asset.criticality:.2f} raises the autonomous-action bar to {bar:.2f}."
            )
        if ctx.predicted_class == 0:
            return "MONITOR", False, ["Classified benign; no action."]

        if fused >= bar and ctx.severity >= self.severity_threshold:
            notes.insert(0, (
                f"Fused confidence {fused:.2f} ≥ {bar:.2f} and severity {ctx.severity:.2f} ≥ "
                f"{self.severity_threshold:.2f}: autonomous response authorised."
            ))
            return "AUTONOMOUS_RESPONSE", True, notes
        if fused >= bar:
            notes.insert(0, (
                f"Fused confidence {fused:.2f} clears the bar but severity {ctx.severity:.2f} is below "
                f"{self.severity_threshold:.2f}: escalated to an analyst rather than executed."
            ))
            return "ANALYST_ESCALATION", False, notes
        if fused >= 0.5:
            notes.insert(0, f"Fused confidence {fused:.2f} supports a threat but is below the "
                            f"{bar:.2f} action bar: queued for analyst review.")
            return "ANALYST_REVIEW", False, notes
        notes.insert(0, f"Fused confidence {fused:.2f} is insufficient to assert a threat; monitoring.")
        return "MONITOR", False, notes
