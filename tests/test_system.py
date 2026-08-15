"""Invariant tests for the CloudShieldGPT++ components.

Run with: .venv/bin/python -m pytest tests -q   (or .venv/bin/python tests/test_system.py)
Each test builds a small corpus rather than depending on the full artifacts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshield.data.campaigns import generate_campaigns
from cloudshield.data.generator import (
    TelemetrySynthesiser,
    allocate_class_counts,
    allocate_records_to_steps,
)
from cloudshield.data.schema import (
    ATTACK_CLASSES,
    BENIGN,
    CLASSES,
    FEATURE_NAMES,
    N_CLASSES,
    N_FEATURES,
)
from cloudshield.detection.metrics import calibrate_threshold, decide, evaluate, false_positive_rate
from cloudshield.graph.daeg import DAEG
from cloudshield.graph.features import propagated_node_features
from cloudshield.graph.topology import build_cloud_graph
from cloudshield.prediction.graph_rag import CampaignMemory, TechniqueKB
from cloudshield.rl.env import ACTIONS, CONTAINMENT, CloudResponseEnv, sample_subestate

RNG = np.random.default_rng(1234)


def _graph(n=4000, e=24000):
    return build_cloud_graph(n, e, np.random.default_rng(7))


# --- schema ----------------------------------------------------------------
def test_schema_shapes():
    assert N_FEATURES == 42, "paper specifies 42 features"
    assert N_CLASSES == 8, "paper specifies 8 classes"
    assert len(set(FEATURE_NAMES)) == 42, "feature names must be unique"
    assert abs(sum(c.prevalence for c in CLASSES) - 1.0) < 1e-6


# --- topology --------------------------------------------------------------
def test_graph_exact_size_and_connectivity():
    g = _graph()
    assert g.n_nodes == 4000
    assert g.n_edges == 24000, "edge budget must land exactly"
    assert (g.degrees == 0).sum() == 0, "no isolated assets"
    keys = g.src.astype(np.int64) * g.n_nodes + g.dst.astype(np.int64)
    assert np.unique(keys).size == keys.size, "edge set must be simple"
    assert (g.src != g.dst).all(), "no self-loops"


def test_csr_matches_edge_list():
    g = _graph(1500, 8000)
    node = int(np.argmax(g.degrees))
    nbrs = set(g.neighbours(node).tolist())
    expected = set(g.dst[g.src == node].tolist()) | set(g.src[g.dst == node].tolist())
    assert nbrs == expected


def test_out_neighbours_follow_direction():
    g = _graph(1200, 6000)
    for node in np.argsort(-g.degrees)[:5]:
        out, _ = g.out_neighbours(int(node))
        assert set(out.tolist()) <= set(g.dst[g.src == node].tolist())


# --- campaigns -------------------------------------------------------------
def test_campaign_steps_follow_real_edges():
    g = _graph()
    cs = generate_campaigns(g, 300, np.random.default_rng(3))
    src, dst, _ = cs.transitions()
    for a, b in zip(src[:400].tolist(), dst[:400].tolist()):
        assert b in set(g.neighbours(a).tolist()), "attacker moved along a non-existent edge"


def test_campaign_timestamps_monotonic_within_campaign():
    g = _graph()
    cs = generate_campaigns(g, 200, np.random.default_rng(4))
    for cid in range(0, 200, 17):
        s = cs.steps_of(cid)
        ts = cs.timestamp[s]
        assert np.all(np.diff(ts) >= 0), "campaign steps must be time-ordered"


# --- generator -------------------------------------------------------------
def test_class_budget_sums_exactly():
    counts = allocate_class_counts(2_450_000)
    assert counts.sum() == 2_450_000
    assert (counts > 0).all()


def test_record_allocation_matches_budget():
    g = _graph()
    cs = generate_campaigns(g, 800, np.random.default_rng(5))
    counts = allocate_class_counts(60000)
    per_step = allocate_records_to_steps(cs.label, counts, np.random.default_rng(6))
    for cls in ATTACK_CLASSES:
        idx = cs.label == cls
        if idx.sum():
            assert per_step[idx].sum() == counts[cls], f"class {cls} record budget mismatch"


def test_features_are_physically_valid():
    g = _graph()
    cfg = {"separability": 3.0, "stealth_fraction": 0.11, "stealth_amplitude": 0.34,
           "archetype_amplitude": 0.6, "node_gain_sigma": 0.3}
    synth = TelemetrySynthesiser(np.random.default_rng(8), g.node_type, cfg)
    labels = np.repeat(np.arange(N_CLASSES, dtype=np.int8), 400)
    nodes = np.random.default_rng(9).integers(0, g.n_nodes, labels.size).astype(np.int32)
    X, stealth = synth.synthesise(labels, nodes)

    assert X.shape == (labels.size, 42)
    assert np.isfinite(X).all(), "no NaN/inf in telemetry"
    assert (X >= 0).all(), "no negative counts, ratios or byte volumes"
    from cloudshield.data.schema import FEATURES
    for j, f in enumerate(FEATURES):
        if f.kind in ("ratio", "score"):
            assert X[:, j].max() <= 1.0 + 1e-6, f"{f.name} must stay in [0,1]"
        if f.kind == "flag":
            assert set(np.unique(X[:, j]).tolist()) <= {0.0, 1.0}, f"{f.name} must be binary"
    assert stealth[labels == BENIGN].sum() == 0, "benign records are never stealth-attenuated"


def test_attack_classes_are_separable_but_not_trivially():
    """Signatures must move the right features without making the task free."""
    g = _graph()
    cfg = {"separability": 3.0, "stealth_fraction": 0.0, "stealth_amplitude": 0.34,
           "archetype_amplitude": 0.6, "node_gain_sigma": 0.3}
    synth = TelemetrySynthesiser(np.random.default_rng(10), g.node_type, cfg)
    nodes = np.random.default_rng(11).integers(0, g.n_nodes, 3000).astype(np.int32)

    benign, _ = synth.synthesise(np.zeros(3000, dtype=np.int8), nodes)
    exfil, _ = synth.synthesise(np.full(3000, 4, dtype=np.int8), nodes)
    j = FEATURE_NAMES.index("egress_bytes_5m")
    assert np.median(exfil[:, j]) > np.median(benign[:, j]) * 3, "exfiltration must raise egress"

    # ...but classes that share a telemetry family must genuinely overlap, or
    # the 8-way problem degenerates into eight independent threshold tests.
    privesc, _ = synth.synthesise(np.full(3000, 2, dtype=np.int8), nodes)
    persist, _ = synth.synthesise(np.full(3000, 7, dtype=np.int8), nodes)
    k = FEATURE_NAMES.index("iam_policy_changes_1h")
    lo, hi = np.percentile(privesc[:, k], [10, 90])
    overlap = ((persist[:, k] >= lo) & (persist[:, k] <= hi)).mean()
    assert overlap > 0.15, (
        f"privilege-escalation and persistence must be confusable on IAM telemetry "
        f"(overlap {overlap:.2%})"
    )


# --- DAEG ------------------------------------------------------------------
def test_daeg_reconstructs_paths_along_edges():
    g = _graph()
    cs = generate_campaigns(g, 60, np.random.default_rng(12))
    d = DAEG(g)
    d.observe_many(cs.node, cs.label, np.full(cs.n_steps, 0.9), cs.timestamp)
    assert len(d.states) > 0
    for (s, t) in d.edges:
        assert t in set(g.neighbours(s).tolist()), "DAEG edge must exist in the topology"
    for p in d.attack_paths(top=5):
        assert 0.0 <= p.severity <= 1.0
        assert len(p.nodes) == len(set(p.nodes)), "paths must not revisit assets"


def test_daeg_ignores_benign_and_decays():
    g = _graph()
    d = DAEG(g)
    d.observe(5, BENIGN, 0.99, 0.0)
    assert len(d.states) == 0, "benign events must not create compromise state"
    d.observe(5, 4, 0.95, 100.0)
    hot = d.states[5].compromise
    d.observe(9, 4, 0.95, 100.0 + 48 * 3600)   # advance the clock
    assert d._decayed(d.states[5]) < hot, "compromise must decay over time"


# --- graph features --------------------------------------------------------
def test_propagated_features_finite_and_shaped():
    g = _graph(2000, 10000)
    f = propagated_node_features(g, hops=2)
    assert f.shape == (2000, 66)
    assert np.isfinite(f).all()


# --- metrics ---------------------------------------------------------------
def test_fpr_definition():
    y = np.array([0, 0, 0, 0, 1, 2])
    p = np.array([0, 3, 0, 0, 1, 2])
    assert abs(false_positive_rate(y, p) - 0.25) < 1e-9


def test_threshold_only_moves_predictions_toward_benign():
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(8), size=5000).astype(np.float32)
    base, strict = decide(probs, 0.0), decide(probs, 0.9)
    assert ((strict == base) | (strict == BENIGN)).all()
    assert (strict == BENIGN).sum() >= (base == BENIGN).sum()


def test_calibration_meets_target_fpr_when_reachable():
    rng = np.random.default_rng(3)
    y = np.concatenate([np.zeros(9000, dtype=np.int64), rng.integers(1, 8, 1000)])
    probs = np.full((10000, 8), 0.01, dtype=np.float32)
    probs[y == 0, 0] = 0.93
    probs[np.arange(10000)[y != 0], y[y != 0]] = 0.93
    probs /= probs.sum(1, keepdims=True)
    thr, _ = calibrate_threshold(probs, y, target_fpr=0.004)
    assert false_positive_rate(y, decide(probs, thr)) <= 0.004 + 1e-9


def test_evaluate_reports_consistent_accuracy():
    y = np.array([0, 1, 2, 3, 0, 1])
    p = np.array([0, 1, 2, 0, 0, 2])
    m = evaluate(y, p)
    assert abs(m["accuracy"] - 4 / 6) < 1e-9
    assert np.array(m["confusion_matrix"]).sum() == 6


# --- Graph-RAG -------------------------------------------------------------
def test_kb_retrieves_matching_technique():
    kb = TechniqueKB()
    q = kb.build_query("DATA_EXFILTRATION", "bucket", ["egress_bytes_5m", "object_bytes_read"])
    hits = kb.retrieve(q, k=3, security_class="DATA_EXFILTRATION")
    assert hits, "retrieval returned nothing"
    assert hits[0][0].security_class == "DATA_EXFILTRATION"
    assert all(h[0].mitigations for h in hits)


def test_campaign_memory_probabilities_normalised():
    g = _graph()
    cs = generate_campaigns(g, 900, np.random.default_rng(13))
    mem = CampaignMemory.fit(cs, g, np.arange(700))
    assert mem.n_observations > 0
    dist = mem.next_tactic_dist(1, "user", 0)
    if dist:
        assert abs(sum(dist.values()) - 1.0) < 1e-6
    lp = mem.next_asset_logprob(1, "user", 0)
    assert abs(sum(np.exp(list(lp.values()))) - 1.0) < 0.35  # smoothed, so approximate


# --- RL --------------------------------------------------------------------
def test_subestate_is_induced_subgraph():
    g = _graph(6000, 30000)
    est = sample_subestate(g, 900, np.random.default_rng(14))
    assert est.n_nodes == 900
    assert est.global_id.size == 900
    assert np.unique(est.global_id).size == 900, "no duplicated assets"
    assert est.indices.max() < 900, "edges must be reindexed into the sub-estate"


def test_env_episode_terminates_and_rewards_are_finite():
    g = _graph()
    est = sample_subestate(g, 400, np.random.default_rng(15))
    env = CloudResponseEnv(est, np.random.default_rng(16), max_steps=25)
    s = env.reset()
    assert s.shape == (26,) and np.isfinite(s).all()
    steps, done = 0, False
    while not done and steps < 40:
        s, r, done, info = env.step(steps % len(ACTIONS))
        assert np.isfinite(s).all() and np.isfinite(r)
        steps += 1
    assert done, "episode must terminate within max_steps"


def test_containment_matrix_is_well_formed():
    assert CONTAINMENT.shape == (len(ACTIONS), 8)
    assert (CONTAINMENT >= 0).all() and (CONTAINMENT <= 1).all()
    assert (CONTAINMENT[:, BENIGN] == 0).all(), "nothing to contain on benign traffic"
    assert CONTAINMENT[ACTIONS.index("revoke_credentials"), 1] > CONTAINMENT[ACTIONS.index("revoke_credentials"), 5], \
        "revoking credentials should beat cryptojacking less than credential access"


# --- agents ----------------------------------------------------------------
def test_orchestrator_decision_ladder():
    from cloudshield.agents.base import AssetInfo, FeatureEvidence, IncidentContext
    from cloudshield.agents.orchestrator import DECISIONS, AgentOrchestrator
    from cloudshield.config import load_config

    cfg = load_config()
    cfg["agents"]["backend"] = "offline"
    orch = AgentOrchestrator(cfg)

    def make(sev, conf, path_len):
        probs = np.full(8, 0.01, dtype=np.float32)
        probs[4] = conf
        probs /= probs.sum()
        return IncidentContext(
            incident_id="T-1", timestamp=0.0,
            asset=AssetInfo(1, "bucket", 3, 0.8, 0.4, 12, {"vm": 5}),
            predicted_class=4, class_probabilities=probs, detection_confidence=float(probs[4]),
            evidence=[FeatureEvidence("egress_bytes_5m", 5e8, 4.1, 0.9, "network", "bytes", "d")],
            severity=sev, attack_path=list(range(path_len)), path_tactics=[1, 2, 3, 4][:path_len],
            blast_radius=50, compromised_assets=path_len,
            predicted_moves=[], next_tactics=[], retrieved_techniques=[], campaign_recall={},
        )

    weak = orch.analyse(make(0.2, 0.30, 1))
    strong = orch.analyse(make(0.95, 0.99, 4))
    assert weak.decision in DECISIONS and strong.decision in DECISIONS
    assert strong.fused_confidence > weak.fused_confidence
    assert not weak.autonomous, "low-severity, low-confidence must never act autonomously"
    assert len(strong.findings) == 4, "all four agents must report"
    assert all(0.0 <= f.confidence <= 1.0 for f in strong.findings)


def test_uncorroborated_detection_does_not_trigger_autonomous_action():
    """A single loud record must not be enough to act on by itself.

    High classifier confidence with no reconstructed campaign behind it should
    land short of AUTONOMOUS_RESPONSE — this is the check that stops the
    automation from isolating production off one anomalous row.
    """
    from cloudshield.agents.base import AssetInfo, FeatureEvidence, IncidentContext
    from cloudshield.agents.orchestrator import AgentOrchestrator
    from cloudshield.config import load_config

    cfg = load_config()
    cfg["agents"]["backend"] = "offline"
    orch = AgentOrchestrator(cfg)

    def ctx(path_len, severity):
        probs = np.full(8, 0.002, dtype=np.float32)
        probs[4] = 0.986
        return IncidentContext(
            incident_id="T-3", timestamp=0.0,
            asset=AssetInfo(7, "bucket", 3, 0.80, 0.5, 20, {"vm": 9}),
            predicted_class=4, class_probabilities=probs, detection_confidence=0.986,
            evidence=[FeatureEvidence("egress_bytes_5m", 9e8, 4.4, 0.9, "network", "bytes", "d"),
                      FeatureEvidence("object_bytes_read", 7e8, 3.9, 0.8, "storage", "bytes", "d")],
            severity=severity, attack_path=list(range(path_len)),
            path_tactics=[1, 2, 3, 4][:path_len], blast_radius=120, compromised_assets=path_len,
            predicted_moves=[], next_tactics=[],
            retrieved_techniques=[{"technique_id": "T1567.002", "name": "Exfil", "tactic": "Exfiltration",
                                   "mitigations": ["egress allow-list"],
                                   "response_actions": ["throttle_egress", "isolate_node"]}],
            campaign_recall={},
        )

    lone = orch.analyse(ctx(path_len=1, severity=0.92))
    corroborated = orch.analyse(ctx(path_len=4, severity=0.92))

    assert not lone.autonomous, (
        f"acted autonomously on an uncorroborated single record "
        f"(fused {lone.fused_confidence:.2f}, decision {lone.decision})"
    )
    assert corroborated.autonomous, "a fully corroborated critical campaign should be actionable"
    assert corroborated.fused_confidence > lone.fused_confidence
    # the response phase must actually see the assessment phase
    assert lone.consensus_detail["phases"]["assessment"] == ["threat_detection", "forensic_analysis"]
    plan = next(f for f in lone.findings if f.agent == "mitigation_planning")
    assert "peer_corroboration" in plan.evidence


def test_agents_never_act_on_benign():
    from cloudshield.agents.base import AssetInfo, IncidentContext
    from cloudshield.agents.orchestrator import AgentOrchestrator
    from cloudshield.config import load_config

    cfg = load_config()
    cfg["agents"]["backend"] = "offline"
    orch = AgentOrchestrator(cfg)
    probs = np.zeros(8, dtype=np.float32); probs[0] = 1.0
    ctx = IncidentContext(
        incident_id="T-2", timestamp=0.0,
        asset=AssetInfo(1, "vm", 2, 0.4, 0.2, 5, {}), predicted_class=0,
        class_probabilities=probs, detection_confidence=1.0, evidence=[], severity=0.9,
        attack_path=[1], path_tactics=[0], blast_radius=1, compromised_assets=1,
        predicted_moves=[], next_tactics=[], retrieved_techniques=[], campaign_recall={},
    )
    d = orch.analyse(ctx)
    assert d.decision == "MONITOR" and not d.autonomous


def _fake_monitor_state():
    """Enough of the API's MonitorState for the assistant's tools to read."""
    import threading

    class FakeState:
        lock = threading.Lock()
        graph_lock = threading.RLock()
        pipeline = None
        incidents = [
            {"incident_id": "CS-000001", "threat_class": "Credential Access",
             "asset": "function#12", "severity": 0.81, "severity_band": "HIGH",
             "decision": "ANALYST_ESCALATION", "autonomous": False, "action": None,
             "fused_confidence": 0.74, "blast_radius": 6, "path_length": 2,
             "stealth": False, "latency_ms": 11.0},
            {"incident_id": "CS-000002", "threat_class": "Cryptojacking",
             "asset": "vm#44", "severity": 0.42, "severity_band": "LOW",
             "decision": "MONITOR", "autonomous": False, "action": None,
             "fused_confidence": 0.31, "blast_radius": 1, "path_length": 1,
             "stealth": True, "latency_ms": 9.0},
        ]
        reports = {"CS-000001": {"incident_id": "CS-000001", "threat_class": "Credential Access",
                                 "decision": "ANALYST_ESCALATION", "severity": 0.81,
                                 "evidence": [{"feature": "failed_auth_ratio"}],
                                 "agent_analysis": [{"agent": "threat_detection", "verdict": "confirmed",
                                                     "confidence": 0.9, "reasoning": ["coherent"]}],
                                 "consensus": {}, "references": []}}

        def status(self):
            return {"severity": 0.81, "incidents": len(self.incidents)}

        def snapshot(self, max_nodes=55):
            return {"nodes": [], "edges": [], "severity": 0.81, "compromised_assets": 0}

    return FakeState()


def test_chat_tools_read_live_state_and_never_invent():
    """The assistant's tools must be plain reads over live state.

    They are the only thing standing between the model and a fabricated
    incident ID, so a miss has to come back as an explicit error rather than
    an empty success the model can paper over.
    """
    from cloudshield.agents.chat import SecurityChat
    from cloudshield.config import load_config

    chat = SecurityChat(load_config(), _fake_monitor_state())
    tools = {t.__name__: t for t in chat._tools()}
    assert set(tools) >= {"get_system_status", "list_incidents", "get_incident",
                          "search_techniques", "explain_feature"}

    chat._begin_turn()
    assert tools["get_system_status"]()["severity"] == 0.81

    listed = tools["list_incidents"](limit=5)
    assert listed["count"] == 2 and listed["incidents"][0]["incident_id"] == "CS-000001"
    # filters must actually filter, or the model reasons over the wrong rows
    assert tools["list_incidents"](min_severity=0.6)["count"] == 1
    assert tools["list_incidents"](threat_class="Cryptojacking")["count"] == 1
    # models fill optional arguments with nulls; that must not end the turn
    assert tools["list_incidents"](limit=None, threat_class=None, min_severity=None)["count"] == 2

    assert tools["get_incident"]("CS-000001")["threat_class"] == "Credential Access"
    assert "error" in tools["get_incident"]("CS-999999"), "a missing report must be an explicit error"
    assert "error" in tools["explain_feature"]("not_a_feature")
    assert tools["explain_feature"]("failed_auth_ratio")["family"]

    calls = chat._end_turn()
    assert len(calls) >= 8, "every tool read must be recorded for the audit trail"
    assert all(c.name and c.summary for c in calls)


def test_chat_tool_annotations_are_real_types():
    """The SDK isinstance()-checks tool arguments against their annotations.

    String annotations (what `from __future__ import annotations` produces)
    make every tool with a required argument fail inside automatic function
    calling, which surfaces to the user as an unexplained internal error.
    """
    import inspect

    from cloudshield.agents.chat import SecurityChat
    from cloudshield.config import load_config

    chat = SecurityChat(load_config(), _fake_monitor_state())
    for tool in chat._tools():
        for name, param in inspect.signature(tool).parameters.items():
            assert not isinstance(param.annotation, str), (
                f"{tool.__name__}({name}) has a string annotation; "
                "automatic function calling will reject it"
            )


def test_chat_is_unavailable_rather_than_fabricated_without_a_key():
    import os

    from cloudshield.agents.chat import ChatUnavailable, SecurityChat
    from cloudshield.config import load_config

    saved = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
    try:
        chat = SecurityChat(load_config(), _fake_monitor_state())
        assert not chat.available and "GEMINI_API_KEY" in chat.reason
        info = chat.info()
        assert info["model"] is None and info["suggestions"]
        try:
            chat.session(None)
            raise AssertionError("session() must refuse without a backend")
        except ChatUnavailable:
            pass
        # the stream contract still holds: an error event, never a fake answer
        events = list(chat.stream("what is happening?"))
        assert len(events) == 1 and events[0]["type"] == "error"
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_chat_free_tier_budget_refuses_before_it_blocks():
    from cloudshield.agents.chat import ChatUnavailable, SecurityChat
    from cloudshield.config import load_config

    cfg = load_config()
    cfg["chat"] = dict(cfg.get("chat", {}))
    cfg["chat"]["free_tier"] = {"requests_per_minute": 4, "requests_per_day": 50,
                                "requests_per_turn": 2}
    chat = SecurityChat(cfg, _fake_monitor_state())
    assert chat.turn_cost == 2

    chat._guard("first question")
    chat._guard("second question")
    try:
        chat._guard("third question")   # 3 × 2 > 4 per minute
        raise AssertionError("the limiter must refuse once the window is spent")
    except ChatUnavailable as exc:
        assert "budget" in str(exc).lower()

    for bad in ("", "   ", "x" * 5000):
        try:
            chat._guard(bad)
            raise AssertionError(f"guard accepted {bad[:12]!r}")
        except ChatUnavailable:
            pass


def test_rate_limit_cooldown_honours_the_delay_the_api_asks_for():
    """A per-minute 429 should cost seconds, not a blanket minute."""
    from cloudshield.agents.llm import _is_rate_limit, _retry_after

    exc = RuntimeError(
        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your "
        "current quota. Please retry in 6.52965165s.', 'status': 'RESOURCE_EXHAUSTED'}}"
    )
    assert _is_rate_limit(exc)
    assert 6.0 < _retry_after(exc) < 10.0
    assert _retry_after(RuntimeError("503 UNAVAILABLE")) == 60.0


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:
            failed += 1
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
