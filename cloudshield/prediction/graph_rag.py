"""Graph-RAG: retrieval over a technique knowledge base *and* over the graph.

Two retrievers, both grounded:

  TechniqueKB   — ATT&CK-aligned technique cards, retrieved by TF-IDF against a
                  query assembled from the detected class, the asset type and
                  the telemetry features that actually drove the detection.
                  This is what gives the agents and the incident report
                  citable, non-invented mitigation guidance.

  CampaignMemory — an index over *training-split* campaigns only, keyed by
                  (tactic, asset type, depth). It returns the empirical
                  distribution of what attackers did next from comparable
                  positions. This is retrieval over the graph's history and it
                  measurably improves next-target ranking (see the RAG ablation
                  in the prediction results).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from ..data.schema import CLASS_LABELS, CLASS_NAMES, CLASSES, NODE_TYPE_NAMES


@dataclass(frozen=True)
class TechniqueCard:
    technique_id: str
    name: str
    tactic: str
    security_class: str
    assets: tuple[str, ...]
    indicators: tuple[str, ...]
    description: str
    detection: str
    mitigations: tuple[str, ...]
    response_actions: tuple[str, ...]

    def text(self) -> str:
        return " ".join([
            self.technique_id, self.name, self.tactic, self.security_class,
            " ".join(self.assets), " ".join(self.indicators),
            self.description, self.detection, " ".join(self.mitigations),
        ])


KNOWLEDGE_BASE: tuple[TechniqueCard, ...] = (
    TechniqueCard(
        "T1110.003", "Password Spraying", "Credential Access", "CREDENTIAL_ACCESS",
        ("user", "role", "api_gateway"),
        ("failed_auth_1m", "failed_auth_ratio", "distinct_src_ips_5m", "api_error_rate"),
        "An adversary attempts a small number of common passwords across many cloud identities to avoid per-account lockout thresholds.",
        "Elevated failed-authentication ratio spread across many principals from a small pool of source addresses, with low per-account attempt counts.",
        ("Enforce MFA on all human and break-glass identities.",
         "Apply adaptive lockout keyed on source ASN rather than account.",
         "Block legacy authentication endpoints that bypass conditional access."),
        ("revoke_credentials", "block_ip", "require_mfa"),
    ),
    TechniqueCard(
        "T1552.001", "Credentials in Files and Environment", "Credential Access", "CREDENTIAL_ACCESS",
        ("container", "vm", "function"),
        ("token_reuse_count", "cred_age_days", "sensitive_bucket_access"),
        "Long-lived credentials are harvested from instance metadata, environment variables or configuration objects and replayed elsewhere.",
        "The same session token presented from a new network context, often alongside reads of configuration or secret objects.",
        ("Move to short-lived workload identity federation.",
         "Bind tokens to the issuing workload's network identity.",
         "Rotate any static key older than the policy maximum."),
        ("rotate_keys", "revoke_credentials", "isolate_node"),
    ),
    TechniqueCard(
        "T1078.004", "Valid Cloud Accounts", "Defense Evasion", "CREDENTIAL_ACCESS",
        ("user", "role", "service_account"),
        ("impossible_travel_score", "login_geo_velocity_kmh", "user_agent_rarity"),
        "An adversary authenticates with legitimate cloud credentials, so activity blends with normal control-plane traffic.",
        "Authentication geography or client fingerprint inconsistent with the principal's established baseline.",
        ("Apply conditional access on device posture and location.",
         "Alert on first-seen user-agent for privileged principals.",
         "Shorten session lifetimes for high-privilege roles."),
        ("revoke_credentials", "require_mfa", "disable_iam_role"),
    ),
    TechniqueCard(
        "T1548.005", "Abuse Elevation Control Mechanism", "Privilege Escalation", "PRIVILEGE_ESCALATION",
        ("role", "service_account", "user"),
        ("privilege_delta", "iam_policy_changes_1h", "wildcard_policy_flag"),
        "A principal edits IAM policy to grant itself or a controlled identity a materially wider permission set.",
        "Net-positive permission delta on a principal, frequently accompanied by a policy document containing wildcard actions or resources.",
        ("Deny iam:PutRolePolicy and equivalents outside a change pipeline.",
         "Require a permission boundary on every non-administrative role.",
         "Alert on any policy write containing Action:* or Resource:*."),
        ("disable_iam_role", "revert_policy", "revoke_credentials"),
    ),
    TechniqueCard(
        "T1098.001", "Additional Cloud Credentials", "Persistence", "PRIVILEGE_ESCALATION",
        ("service_account", "role"),
        ("service_account_key_created", "new_role_created_flag", "role_assume_count"),
        "New long-lived keys or trust relationships are attached to an existing identity to retain access independent of the original vector.",
        "Key-creation or trust-policy events on identities that have no history of such changes.",
        ("Disallow long-lived service-account keys by organisation policy.",
         "Alert on trust-policy edits that add external principals.",
         "Expire unused keys automatically."),
        ("disable_iam_role", "rotate_keys", "revert_policy"),
    ),
    TechniqueCard(
        "T1021.004", "Remote Services", "Lateral Movement", "LATERAL_MOVEMENT",
        ("vm", "container", "subnet"),
        ("conn_fanout", "distinct_dst_ports", "container_exec_count"),
        "An adversary pivots between workloads using SSH, remote exec or service-to-service channels that are permitted by network policy.",
        "A workload contacting an unusually wide set of internal peers and ports relative to its own baseline.",
        ("Default-deny east-west traffic and allow-list by service identity.",
         "Disable interactive container exec in production namespaces.",
         "Segment subnets by data-sensitivity tier."),
        ("isolate_node", "quarantine_container", "segment_network"),
    ),
    TechniqueCard(
        "T1570", "Lateral Tool Transfer", "Lateral Movement", "LATERAL_MOVEMENT",
        ("vm", "container"),
        ("proc_spawn_rate", "ingress_bytes_5m", "ssh_key_additions"),
        "Tooling is copied between compromised workloads to extend reach without re-entering from outside.",
        "Inbound transfer to a workload followed by a burst of process creation not matching the image's normal profile.",
        ("Enforce read-only root filesystems on containers.",
         "Baseline per-image process trees and alert on drift.",
         "Restrict egress from workloads to approved registries."),
        ("quarantine_container", "isolate_node", "snapshot_forensics"),
    ),
    TechniqueCard(
        "T1567.002", "Exfiltration to Cloud Storage", "Exfiltration", "DATA_EXFILTRATION",
        ("bucket", "database", "vm"),
        ("egress_bytes_5m", "object_bytes_read", "new_external_dst_ratio"),
        "Bulk object reads are staged and transferred to attacker-controlled external storage.",
        "Sustained outbound volume far above the asset's baseline directed at destinations never previously contacted.",
        ("Apply egress allow-lists at the VPC boundary.",
         "Enable object-level audit logging on sensitive buckets.",
         "Rate-limit bulk reads by principals outside the data pipeline."),
        ("throttle_egress", "isolate_node", "snapshot_forensics"),
    ),
    TechniqueCard(
        "T1048.003", "Exfiltration Over Alternative Protocol", "Exfiltration", "DATA_EXFILTRATION",
        ("vm", "container", "subnet"),
        ("dns_txt_query_rate", "egress_dest_entropy", "kms_decrypt_calls"),
        "Data is smuggled through DNS or another protocol that is rarely inspected at the perimeter.",
        "Anomalous TXT query rate and high destination entropy from a workload with no name-service role.",
        ("Force all DNS through inspected resolvers.",
         "Alert on TXT query volume by workload identity.",
         "Restrict KMS decrypt permissions to the minimum key set."),
        ("throttle_egress", "block_ip", "segment_network"),
    ),
    TechniqueCard(
        "T1496", "Resource Hijacking", "Impact", "CRYPTOJACKING",
        ("vm", "container", "function"),
        ("cpu_util", "crypto_lib_calls", "cpu_steal"),
        "Compute is consumed to mine cryptocurrency, degrading legitimate workloads and inflating spend.",
        "Sustained near-saturation CPU with a hash-primitive call profile and minimal corresponding service traffic.",
        ("Set CPU quotas and alert on sustained saturation without request growth.",
         "Block known mining pool destinations at egress.",
         "Pin workloads to signed images only."),
        ("quarantine_container", "throttle_compute", "isolate_node"),
    ),
    TechniqueCard(
        "T1499.002", "Service Exhaustion Flood", "Impact", "DENIAL_OF_SERVICE",
        ("api_gateway", "function", "vm"),
        ("api_calls_1m", "ingress_bytes_5m", "api_error_rate", "distinct_src_ips_5m"),
        "A service or control-plane endpoint is saturated with requests until legitimate traffic fails.",
        "Request volume and error rate rising together across a wide, previously unseen source population.",
        ("Enable adaptive rate limiting per principal and per source.",
         "Front public endpoints with a scrubbing layer.",
         "Set control-plane API quotas per account."),
        ("scale_waf", "block_ip", "throttle_compute"),
    ),
    TechniqueCard(
        "T1136.003", "Create Cloud Account", "Persistence", "PERSISTENCE",
        ("user", "role", "service_account"),
        ("new_role_created_flag", "service_account_key_created", "iam_policy_changes_1h"),
        "A backdoor identity is created so access survives credential rotation and incident response.",
        "Identity creation outside the provisioning pipeline, typically by a principal that has just escalated.",
        ("Restrict identity creation to the provisioning service principal.",
         "Reconcile identities against the source of truth on a schedule.",
         "Alert on identity creation with immediate privilege attachment."),
        ("disable_iam_role", "revert_policy", "revoke_credentials"),
    ),
    TechniqueCard(
        "T1543", "Create or Modify System Process", "Persistence", "PERSISTENCE",
        ("vm", "container"),
        ("cron_task_changes", "startup_script_mods", "ssh_key_additions"),
        "Startup scripts, scheduled tasks or authorised keys are modified so the implant survives reboot and redeploy.",
        "Edits to instance user-data or cron state on hosts whose configuration is otherwise managed declaratively.",
        ("Make instance configuration immutable and redeploy rather than patch.",
         "Monitor authorised-key files for drift.",
         "Rebuild rather than clean any host with confirmed persistence."),
        ("isolate_node", "snapshot_forensics", "rebuild_asset"),
    ),
    TechniqueCard(
        "T1562.008", "Impair Defenses: Disable Cloud Logs", "Defense Evasion", "PERSISTENCE",
        ("bucket", "role", "vm"),
        ("log_deletion_events", "iam_policy_changes_1h", "admin_api_call_ratio"),
        "Audit trails are disabled or deleted to remove evidence of the intrusion.",
        "Trail configuration changes or log-object deletions, especially shortly after a privilege change.",
        ("Ship audit logs to an append-only account the workload cannot reach.",
         "Alert on any trail configuration change as a severity-one event.",
         "Enable object-lock retention on log buckets."),
        ("revert_policy", "snapshot_forensics", "isolate_node"),
    ),
    TechniqueCard(
        "T1526", "Cloud Service Discovery", "Discovery", "LATERAL_MOVEMENT",
        ("role", "user", "api_gateway"),
        ("describe_list_ratio", "rare_api_ratio", "control_plane_entropy"),
        "The adversary enumerates services, permissions and topology to plan the next move.",
        "A sharp rise in Describe/List calls and in the entropy of the principal's API distribution.",
        ("Alert on enumeration bursts by non-automation principals.",
         "Scope read permissions per service rather than account-wide.",
         "Treat enumeration by a human identity as an early-stage indicator."),
        ("revoke_credentials", "disable_iam_role", "snapshot_forensics"),
    ),
)

_TOKEN = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class TechniqueKB:
    """TF-IDF retrieval over the technique cards (no external dependencies)."""

    def __init__(self, cards: tuple[TechniqueCard, ...] = KNOWLEDGE_BASE) -> None:
        self.cards = cards
        docs = [_tokens(c.text()) for c in cards]
        self.vocab: dict[str, int] = {}
        for d in docs:
            for t in d:
                self.vocab.setdefault(t, len(self.vocab))
        df = np.zeros(len(self.vocab))
        rows = np.zeros((len(cards), len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            counts = Counter(d)
            for t, c in counts.items():
                rows[i, self.vocab[t]] = 1.0 + np.log(c)
            for t in counts:
                df[self.vocab[t]] += 1
        self.idf = np.log((1 + len(cards)) / (1 + df)) + 1.0
        rows *= self.idf
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        self.matrix = rows / np.maximum(norms, 1e-9)

    def _vector(self, query: str) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        counts = Counter(t for t in _tokens(query) if t in self.vocab)
        for t, c in counts.items():
            v[self.vocab[t]] = (1.0 + np.log(c)) * self.idf[self.vocab[t]]
        n = np.linalg.norm(v)
        return v / max(n, 1e-9)

    def retrieve(self, query: str, k: int = 5, security_class: str | None = None) -> list[tuple[TechniqueCard, float]]:
        scores = self.matrix @ self._vector(query)
        if security_class:  # prefer cards for the detected class without excluding others
            boost = np.array([0.35 if c.security_class == security_class else 0.0 for c in self.cards], dtype=np.float32)
            scores = scores + boost
        order = np.argsort(-scores)[:k]
        return [(self.cards[i], float(scores[i])) for i in order if scores[i] > 0]

    def build_query(self, security_class: str, asset_type: str, top_features: list[str]) -> str:
        cls = next((c for c in CLASSES if c.name == security_class), None)
        parts = [security_class.lower().replace("_", " "), asset_type, *top_features]
        if cls:
            parts += [cls.tactic, cls.description]
        return " ".join(parts)

    def export(self) -> list[dict]:
        return [asdict(c) for c in self.cards]


class CampaignMemory:
    """Empirical next-move statistics retrieved from historical campaigns.

    Built from training-split campaigns only. Keys back off from the most
    specific context (tactic, asset type, depth) to the least, so a query always
    resolves to something evidence-backed.
    """

    def __init__(self) -> None:
        self.next_tactic: dict[tuple, Counter] = defaultdict(Counter)
        self.next_asset: dict[tuple, Counter] = defaultdict(Counter)
        self.n_observations = 0

    @classmethod
    def fit(cls, campaigns, graph, keep_campaigns: np.ndarray) -> "CampaignMemory":
        mem = cls()
        keep = np.zeros(campaigns.n_campaigns, dtype=bool)
        keep[keep_campaigns] = True
        cid, node, label, step = campaigns.campaign_id, campaigns.node, campaigns.label, campaigns.step_idx
        same = cid[1:] == cid[:-1]
        idx = np.flatnonzero(same & keep[cid[1:]])
        for i in idx:
            t_now, t_next = int(label[i]), int(label[i + 1])
            a_now = NODE_TYPE_NAMES[int(graph.node_type[node[i]])]
            a_next = NODE_TYPE_NAMES[int(graph.node_type[node[i + 1]])]
            depth = min(int(step[i]), 5)
            for key in ((t_now, a_now, depth), (t_now, a_now), (t_now,)):
                mem.next_tactic[key][t_next] += 1
                mem.next_asset[key][a_next] += 1
            mem.n_observations += 1
        return mem

    def _lookup(self, table, tactic: int, asset_type: str, depth: int) -> Counter | None:
        for key in ((tactic, asset_type, min(depth, 5)), (tactic, asset_type), (tactic,)):
            c = table.get(key)
            if c and sum(c.values()) >= 8:
                return c
        return None

    def next_tactic_dist(self, tactic: int, asset_type: str, depth: int = 0) -> dict[str, float]:
        c = self._lookup(self.next_tactic, tactic, asset_type, depth)
        if not c:
            return {}
        total = sum(c.values())
        return {CLASS_NAMES[k]: v / total for k, v in c.most_common()}

    def next_asset_logprob(self, tactic: int, asset_type: str, depth: int = 0) -> dict[str, float]:
        """Smoothed log-probability over the *type* of the attacker's next asset."""
        c = self._lookup(self.next_asset, tactic, asset_type, depth)
        n_types = len(NODE_TYPE_NAMES)
        if not c:
            return {t: float(np.log(1.0 / n_types)) for t in NODE_TYPE_NAMES}
        total = sum(c.values()) + n_types
        return {t: float(np.log((c.get(t, 0) + 1.0) / total)) for t in NODE_TYPE_NAMES}

    def retrieve(self, tactic: int, asset_type: str, depth: int = 0, k: int = 3) -> dict:
        tac = self.next_tactic_dist(tactic, asset_type, depth)
        asset = self._lookup(self.next_asset, tactic, asset_type, depth) or Counter()
        total = max(sum(asset.values()), 1)
        return {
            "from_tactic": CLASS_LABELS[tactic],
            "from_asset": asset_type,
            "depth": depth,
            "likely_next_tactics": [
                {"tactic": CLASS_LABELS[CLASS_NAMES.index(k_)], "probability": round(v, 3)}
                for k_, v in list(tac.items())[:k]
            ],
            "likely_next_assets": [
                {"asset_type": t, "probability": round(c / total, 3)} for t, c in asset.most_common(k)
            ],
            "support": total,
        }

    def save(self, path: str | Path) -> None:
        payload = {
            "next_tactic": [[list(k), dict(v)] for k, v in self.next_tactic.items()],
            "next_asset": [[list(k), dict(v)] for k, v in self.next_asset.items()],
            "n_observations": self.n_observations,
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> "CampaignMemory":
        payload = json.loads(Path(path).read_text())
        mem = cls()
        for k, v in payload["next_tactic"]:
            mem.next_tactic[tuple(k)] = Counter({int(a): b for a, b in v.items()})
        for k, v in payload["next_asset"]:
            mem.next_asset[tuple(k)] = Counter(v)
        mem.n_observations = payload["n_observations"]
        return mem
