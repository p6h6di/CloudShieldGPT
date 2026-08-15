"""Runtime pipeline: one classified event in, one security decision out.

Wires detection → DAEG → next-target prediction → Graph-RAG → multi-agent
analysis → (optionally) autonomous RL response, and records stage-by-stage
latency so the end-to-end budget is measurable rather than asserted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .agents.base import IncidentContext, PredictedMove, build_asset_info, build_evidence
from .agents.orchestrator import AgentOrchestrator, SecurityDecision
from .config import artifact
from .data.campaigns import CampaignSet
from .data.loader import Corpus, load_corpus
from .data.schema import BENIGN, CLASS_LABELS, EDGE_TYPES, NODE_TYPE_NAMES
from .detection.explain import saliency
from .detection.metrics import decide
from .detection.model import build_detector
from .graph.daeg import DAEG
from .prediction.gnn import CandidateBuilder, NextTargetGNN, to_torch
from .prediction.graph_rag import CampaignMemory, TechniqueKB


@dataclass
class StageTimings:
    detection_ms: float = 0.0
    graph_ms: float = 0.0
    prediction_ms: float = 0.0
    retrieval_ms: float = 0.0
    agents_ms: float = 0.0
    response_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (self.detection_ms + self.graph_ms + self.prediction_ms
                + self.retrieval_ms + self.agents_ms + self.response_ms)

    def to_dict(self) -> dict:
        return {
            "detection_ms": round(self.detection_ms, 3),
            "graph_ms": round(self.graph_ms, 3),
            "prediction_ms": round(self.prediction_ms, 3),
            "retrieval_ms": round(self.retrieval_ms, 3),
            "agents_ms": round(self.agents_ms, 3),
            "response_ms": round(self.response_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class Incident:
    context: IncidentContext
    decision: SecurityDecision
    timings: StageTimings
    response: dict | None = None

    def to_dict(self) -> dict:
        return {
            "context": self.context.to_dict(),
            "decision": self.decision.to_dict(),
            "timings": self.timings.to_dict(),
            "response": self.response,
        }


class CloudShieldPipeline:
    def __init__(self, cfg, corpus: Corpus | None = None, load_responder: bool = True) -> None:
        self.cfg = cfg
        self.corpus = corpus if corpus is not None else load_corpus(cfg)
        self.graph = self.corpus.graph
        self.daeg = DAEG(self.graph)
        self.kb = TechniqueKB()
        self.orchestrator = AgentOrchestrator(cfg)
        self._incident_seq = 0

        self.detector, self.threshold = self._load_detector()
        self.predictor, self.builder = self._load_predictor()
        self.memory = self._load_memory()
        self.responder = self._load_responder() if load_responder else None
        self.campaigns: CampaignSet | None = None

    # --- component loading --------------------------------------------------
    def _load_detector(self):
        path = artifact(self.cfg, "models", "cloudshield.pt")
        model = build_detector(self.cfg, self.corpus)
        thr = 0.0
        if path.exists():
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            thr = float(ckpt.get("meta", {}).get("threshold", 0.0))
        else:
            print("[pipeline] no trained detector found; using an untrained model")
        model.eval()
        return model, thr

    def _load_predictor(self):
        path = artifact(self.cfg, "models", "predictor.pt")
        node_feat = self.corpus.node_feat
        builder = CandidateBuilder(self.graph, node_feat, int(self.cfg["prediction"]["n_candidates"]))
        model = NextTargetGNN(
            node_in=node_feat.shape[1],
            hidden=int(self.cfg["prediction"]["hidden"]),
            layers=int(self.cfg["prediction"]["layers"]),
            emb_dim=int(self.cfg["prediction"]["emb_dim"]),
        )
        if path.exists():
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
        else:
            print("[pipeline] no trained predictor found; using an untrained model")
        model.eval()
        return model, builder

    def _load_memory(self):
        path = artifact(self.cfg, "models", "campaign_memory.json")
        return CampaignMemory.load(path) if path.exists() else CampaignMemory()

    def _load_responder(self):
        from .rl.agent import ResponseAgent

        path = artifact(self.cfg, "models", "responder.pt")
        if not path.exists():
            return None
        return ResponseAgent.load(path, self.cfg)

    # --- inference ----------------------------------------------------------
    def classify(self, record_idx: int) -> tuple[np.ndarray, int]:
        b = self.corpus.batch(np.array([record_idx]))
        with torch.no_grad():
            probs = torch.softmax(
                self.detector(
                    torch.from_numpy(b["x"]), torch.from_numpy(b["seq"]), torch.from_numpy(b["g"])
                ), dim=-1
            ).numpy()
        return probs[0], int(decide(probs, self.threshold)[0])

    def predict_next(self, node: int, tactic: int, depth: int, severity: float, top: int = 3) -> list[PredictedMove]:
        batch = self.builder.build_batch([node], [tactic], [depth], rng=np.random.default_rng(0),
                                         severity=severity)
        if not batch["mask"].any():
            return []
        with torch.no_grad():
            logits = self.predictor(**to_torch(batch)).numpy()[0]
        mask = batch["mask"][0]
        probs = _softmax_masked(logits, mask)
        cand, etypes = batch["cand_ids"][0], batch["cand_etype"][0]
        return [
            PredictedMove(
                node_id=int(cand[i]),
                asset_type=NODE_TYPE_NAMES[int(self.graph.node_type[cand[i]])],
                probability=float(probs[i]),
                criticality=float(self.graph.criticality[cand[i]]),
                edge_type=EDGE_TYPES[int(etypes[i])],
            )
            for i in np.argsort(-probs)[:top] if mask[i]
        ]

    def process_event(self, record_idx: int, run_agents: bool = True, autonomous: bool = True) -> Incident | None:
        """Full pipeline for one telemetry record. Returns None for events that
        are classified benign (the common case)."""
        t = StageTimings()
        c = self.corpus

        t0 = time.perf_counter()
        probs, pred = self.classify(record_idx)
        t.detection_ms = (time.perf_counter() - t0) * 1000.0
        if pred == BENIGN:
            return None

        node = int(c.node[record_idx])
        ts = float(c.timestamp[record_idx])
        confidence = float(probs[pred])

        t0 = time.perf_counter()
        self.daeg.observe(node, pred, confidence, ts)
        paths = self.daeg.attack_paths(min_len=1, top=1)
        path = paths[0] if paths else None
        chain = path.nodes if path else [node]
        tactics = path.tactics if path else [pred]
        severity = self.daeg.severity()
        blast = path.blast_radius if path else self.daeg.blast_radius([node])
        t.graph_ms = (time.perf_counter() - t0) * 1000.0

        depth = max(len(chain) - 1, 0)
        t0 = time.perf_counter()
        moves = self.predict_next(node, pred, depth, severity)
        t.prediction_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        x_scaled = c.X[record_idx]
        attribution = saliency(self.detector, x_scaled, c.X[c.seq[record_idx]],
                               c.node_feat[node], target=pred)
        x_raw = _unscale(c.scaler, x_scaled)
        evidence = build_evidence(x_scaled, x_raw, attribution)
        asset = build_asset_info(self.graph, node)
        query = self.kb.build_query(
            security_class=_class_name(pred), asset_type=asset.asset_type,
            top_features=[e.name for e in evidence[:4]],
        )
        cards = self.kb.retrieve(query, k=int(self.cfg["prediction"]["rag_top_k"]),
                                 security_class=_class_name(pred))
        recall = self.memory.retrieve(pred, asset.asset_type, depth)
        t.retrieval_ms = (time.perf_counter() - t0) * 1000.0

        self._incident_seq += 1
        ctx = IncidentContext(
            incident_id=f"CS-{self._incident_seq:06d}",
            timestamp=ts,
            asset=asset,
            predicted_class=pred,
            class_probabilities=probs,
            detection_confidence=confidence,
            evidence=evidence,
            severity=severity,
            attack_path=chain,
            path_tactics=tactics,
            blast_radius=blast,
            compromised_assets=len(self.daeg.states),
            predicted_moves=moves,
            next_tactics=recall.get("likely_next_tactics", []),
            retrieved_techniques=[_card_dict(card, score) for card, score in cards],
            campaign_recall=recall,
            stealth=bool(c.stealth[record_idx]),
            true_class=int(c.y[record_idx]),
        )

        if not run_agents:
            decision = None
            t.agents_ms = 0.0
        else:
            t0 = time.perf_counter()
            decision = self.orchestrator.analyse(ctx)
            t.agents_ms = (time.perf_counter() - t0) * 1000.0

        response = None
        if decision is not None and decision.autonomous and autonomous and self.responder is not None:
            t0 = time.perf_counter()
            response = self.responder.respond(self.daeg, ctx)
            t.response_ms = (time.perf_counter() - t0) * 1000.0

        return Incident(context=ctx, decision=decision, timings=t, response=response)

    def reset(self) -> None:
        self.daeg = DAEG(self.graph)
        self._incident_seq = 0


def _softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(logits, dtype=np.float32)
    if not mask.any():
        return out
    z = logits[mask] - logits[mask].max()
    e = np.exp(z)
    out[mask] = e / e.sum()
    return out


def _unscale(scaler, x_scaled: np.ndarray) -> np.ndarray:
    from .data.loader import LOG_MASK

    v = x_scaled * scaler.std + scaler.mean
    out = v.copy()
    out[LOG_MASK] = np.expm1(np.clip(v[LOG_MASK], 0, 30))
    return out


def _class_name(idx: int) -> str:
    from .data.schema import CLASS_NAMES

    return CLASS_NAMES[idx]


def _card_dict(card, score: float) -> dict:
    return {
        "technique_id": card.technique_id, "name": card.name, "tactic": card.tactic,
        "score": round(float(score), 4), "detection": card.detection,
        "description": card.description, "mitigations": list(card.mitigations),
        "response_actions": list(card.response_actions),
    }
