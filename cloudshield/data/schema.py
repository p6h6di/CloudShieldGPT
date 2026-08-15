"""Feature schema, security taxonomy and cloud asset model.

42 features across 7 telemetry families, 8 security classes. Every downstream
component (detector, GNN, agents, reports) refers back to these names so that
explanations stay grounded in real column semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["count", "ratio", "bytes", "score", "flag", "gauge"]


@dataclass(frozen=True)
class Feature:
    name: str
    family: str
    kind: Kind
    unit: str
    description: str


FEATURES: tuple[Feature, ...] = (
    # --- identity & authentication (8) -------------------------------------
    Feature("failed_auth_1m", "identity", "count", "events/min", "Failed authentication attempts in the last minute"),
    Feature("failed_auth_ratio", "identity", "ratio", "fraction", "Failed over total authentication attempts"),
    Feature("distinct_src_ips_5m", "identity", "count", "ips/5min", "Distinct source IPs used by the principal"),
    Feature("mfa_challenge_rate", "identity", "ratio", "fraction", "Share of sessions hitting an MFA challenge"),
    Feature("cred_age_days", "identity", "gauge", "days", "Age of the credential presented"),
    Feature("token_reuse_count", "identity", "count", "events", "Reuse of a session token across contexts"),
    Feature("login_geo_velocity_kmh", "identity", "gauge", "km/h", "Implied travel speed between consecutive logins"),
    Feature("impossible_travel_score", "identity", "score", "0-1", "Likelihood the login geography is physically impossible"),
    # --- IAM & policy (7) ---------------------------------------------------
    Feature("iam_policy_changes_1h", "iam", "count", "changes/h", "IAM policy mutations attributed to the principal"),
    Feature("privilege_delta", "iam", "gauge", "perm-score", "Net increase in effective permission scope"),
    Feature("role_assume_count", "iam", "count", "events", "AssumeRole / impersonation calls"),
    Feature("wildcard_policy_flag", "iam", "flag", "0/1", "A policy granting wildcard actions or resources was written"),
    Feature("new_role_created_flag", "iam", "flag", "0/1", "A new role or principal was created"),
    Feature("service_account_key_created", "iam", "count", "keys", "Long-lived service-account keys minted"),
    Feature("admin_api_call_ratio", "iam", "ratio", "fraction", "Share of API calls that are administrative"),
    # --- control plane / API (6) -------------------------------------------
    Feature("api_calls_1m", "control_plane", "count", "calls/min", "Control-plane API call volume"),
    Feature("api_error_rate", "control_plane", "ratio", "fraction", "AccessDenied / error responses over all calls"),
    Feature("rare_api_ratio", "control_plane", "ratio", "fraction", "Share of calls rare for this principal's baseline"),
    Feature("describe_list_ratio", "control_plane", "ratio", "fraction", "Describe/List calls over all calls (reconnaissance)"),
    Feature("control_plane_entropy", "control_plane", "score", "bits", "Shannon entropy of the API-call distribution"),
    Feature("user_agent_rarity", "control_plane", "score", "0-1", "Rarity of the client user-agent fingerprint"),
    # --- network (7) --------------------------------------------------------
    Feature("egress_bytes_5m", "network", "bytes", "bytes/5min", "Outbound bytes from the asset"),
    Feature("ingress_bytes_5m", "network", "bytes", "bytes/5min", "Inbound bytes to the asset"),
    Feature("egress_dest_entropy", "network", "score", "bits", "Entropy over outbound destination addresses"),
    Feature("distinct_dst_ports", "network", "count", "ports", "Distinct destination ports contacted"),
    Feature("new_external_dst_ratio", "network", "ratio", "fraction", "Share of flows to never-before-seen externals"),
    Feature("dns_txt_query_rate", "network", "count", "queries/min", "DNS TXT queries (tunnelling indicator)"),
    Feature("conn_fanout", "network", "count", "peers", "Distinct internal peers contacted (east-west spread)"),
    # --- compute / workload (6) --------------------------------------------
    Feature("cpu_util", "compute", "ratio", "fraction", "CPU utilisation of the workload"),
    Feature("cpu_steal", "compute", "ratio", "fraction", "Hypervisor CPU steal time"),
    Feature("mem_util", "compute", "ratio", "fraction", "Memory utilisation"),
    Feature("proc_spawn_rate", "compute", "count", "procs/min", "Process creation rate inside the workload"),
    Feature("container_exec_count", "compute", "count", "execs", "Interactive exec sessions into containers"),
    Feature("crypto_lib_calls", "compute", "count", "calls/min", "Hash/crypto primitive call rate"),
    # --- storage & data (4) -------------------------------------------------
    Feature("object_read_ops_5m", "storage", "count", "ops/5min", "Object-store read operations"),
    Feature("object_bytes_read", "storage", "bytes", "bytes/5min", "Bytes read from object storage"),
    Feature("sensitive_bucket_access", "storage", "count", "events", "Accesses to buckets tagged sensitive"),
    Feature("kms_decrypt_calls", "storage", "count", "calls", "KMS Decrypt invocations"),
    # --- persistence & host (4) --------------------------------------------
    Feature("cron_task_changes", "persistence", "count", "changes", "Scheduled-task or cron modifications"),
    Feature("startup_script_mods", "persistence", "count", "changes", "Instance startup / user-data script edits"),
    Feature("ssh_key_additions", "persistence", "count", "keys", "Authorised SSH keys added"),
    Feature("log_deletion_events", "persistence", "count", "events", "Audit-log deletion or trail tampering events"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_INDEX: dict[str, int] = {f.name: i for i, f in enumerate(FEATURES)}
FAMILIES: tuple[str, ...] = tuple(dict.fromkeys(f.family for f in FEATURES))
N_FEATURES = len(FEATURES)
assert N_FEATURES == 42, f"schema drift: {N_FEATURES} features"


@dataclass(frozen=True)
class SecurityClass:
    idx: int
    name: str
    label: str
    tactic: str
    attck: str
    base_severity: float
    prevalence: float
    description: str


CLASSES: tuple[SecurityClass, ...] = (
    SecurityClass(0, "BENIGN", "Benign", "-", "-", 0.00, 0.6180,
                  "Normal cloud operations with no adversarial intent."),
    SecurityClass(1, "CREDENTIAL_ACCESS", "Credential Access", "Credential Access", "TA0006 / T1110, T1552", 0.62, 0.0760,
                  "Password spraying, token theft and secret harvesting against cloud identities."),
    SecurityClass(2, "PRIVILEGE_ESCALATION", "Privilege Escalation", "Privilege Escalation", "TA0004 / T1078.004, T1548", 0.81, 0.0605,
                  "Abuse of IAM policy edits or role assumption to widen effective permissions."),
    SecurityClass(3, "LATERAL_MOVEMENT", "Lateral Movement", "Lateral Movement", "TA0008 / T1021, T1570", 0.74, 0.0640,
                  "East-west movement between workloads, subnets and accounts."),
    SecurityClass(4, "DATA_EXFILTRATION", "Data Exfiltration", "Exfiltration", "TA0010 / T1567, T1048", 0.93, 0.0525,
                  "Bulk staging and outbound transfer of sensitive objects."),
    SecurityClass(5, "CRYPTOJACKING", "Cryptojacking", "Impact", "TA0040 / T1496", 0.48, 0.0490,
                  "Unauthorised compute consumption for coin mining."),
    SecurityClass(6, "DENIAL_OF_SERVICE", "Denial of Service", "Impact", "TA0040 / T1498, T1499", 0.69, 0.0455,
                  "Volumetric or control-plane resource exhaustion."),
    SecurityClass(7, "PERSISTENCE", "Persistence / Backdoor", "Persistence", "TA0003 / T1098, T1136", 0.77, 0.0345,
                  "Backdoor identities, startup-script implants and audit-trail tampering."),
)

CLASS_NAMES: tuple[str, ...] = tuple(c.name for c in CLASSES)
CLASS_LABELS: tuple[str, ...] = tuple(c.label for c in CLASSES)
N_CLASSES = len(CLASSES)
assert N_CLASSES == 8, f"taxonomy drift: {N_CLASSES} classes"
BENIGN = 0
ATTACK_CLASSES: tuple[int, ...] = tuple(c.idx for c in CLASSES if c.idx != BENIGN)


# --- cloud asset model ------------------------------------------------------
@dataclass(frozen=True)
class NodeType:
    idx: int
    name: str
    tier: int          # 0 identity, 1 control, 2 compute, 3 data
    criticality: float # business impact if compromised
    share: float


NODE_TYPES: tuple[NodeType, ...] = (
    NodeType(0, "user", 0, 0.45, 0.155),
    NodeType(1, "role", 0, 0.60, 0.115),
    NodeType(2, "service_account", 0, 0.66, 0.085),
    NodeType(3, "api_gateway", 1, 0.58, 0.045),
    NodeType(4, "function", 1, 0.40, 0.115),
    NodeType(5, "vm", 2, 0.52, 0.150),
    NodeType(6, "container", 2, 0.44, 0.170),
    NodeType(7, "subnet", 2, 0.35, 0.040),
    NodeType(8, "bucket", 3, 0.86, 0.070),
    NodeType(9, "database", 3, 0.94, 0.035),
    NodeType(10, "key_vault", 3, 0.97, 0.020),
)
NODE_TYPE_NAMES: tuple[str, ...] = tuple(n.name for n in NODE_TYPES)
N_NODE_TYPES = len(NODE_TYPES)

EDGE_TYPES: tuple[str, ...] = (
    "can_assume",    # identity -> identity
    "authenticates", # identity -> control
    "invokes",       # control -> compute
    "connects_to",   # compute -> compute
    "hosts",         # compute -> compute
    "reads_from",    # compute -> data
    "writes_to",     # compute -> data
    "trusts",        # cross-account trust
)
N_EDGE_TYPES = len(EDGE_TYPES)

# Which asset tiers each attack class predominantly acts on. Used by the
# campaign generator and by the RL environment's damage model.
CLASS_TARGET_TIERS: dict[int, tuple[int, ...]] = {
    1: (0, 1),
    2: (0, 1),
    3: (1, 2),
    4: (2, 3),
    5: (2,),
    6: (1, 2),
    7: (0, 2),
}

# Ordered tactic chain used when synthesising multi-stage campaigns.
CAMPAIGN_CHAIN: tuple[int, ...] = (1, 2, 3, 7, 4)


def feature_family_slice(family: str) -> list[int]:
    return [i for i, f in enumerate(FEATURES) if f.family == family]


def class_by_name(name: str) -> SecurityClass:
    for c in CLASSES:
        if c.name == name or c.label == name:
            return c
    raise KeyError(name)
