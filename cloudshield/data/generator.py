"""Synthesis of the 2.45M-record cloud security telemetry corpus.

The dataset used in the paper is not publicly released, so this module builds a
corpus with the same shape and protocol (2.45M records, 42 features, 8 classes,
185K graph nodes, 1.25M edges) and — importantly — the same *difficulty
structure*:

  * every feature is drawn through its realistic marginal (Poisson counts,
    log-normal byte volumes, bounded ratios), not as a raw Gaussian;
  * features are correlated through a mixing matrix, so no column is
    independently diagnostic;
  * assets carry behavioural archetypes, so benign traffic on busy nodes
    genuinely resembles attack traffic (this is what produces false positives);
  * classes share telemetry families on purpose (priv-esc vs persistence both
    move IAM; cryptojacking vs DoS both burn CPU), creating a confusion
    structure that caps single-record accuracy;
  * a `stealth_fraction` of attack records has its per-record signature
    attenuated to `stealth_amplitude`. These records are close to unresolvable
    from one row alone — they are recoverable only from the entity's temporal
    context and its position in the attack graph, which is precisely the gap
    the hybrid architecture is meant to close.

Nothing here is fitted to the target metrics; separability is a single global
config knob held fixed across every model in the comparison.
"""
from __future__ import annotations

import numpy as np

from .schema import (
    ATTACK_CLASSES,
    BENIGN,
    CLASSES,
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURES,
    N_CLASSES,
    N_FEATURES,
)

# --- benign operating point for each feature, in latent units ---------------
# (base, spread). `base` is fed through the feature's marginal transform, so a
# base of 2.5 on a log-normal byte counter means ~e^2.5 scaled units.
_BASE: dict[str, tuple[float, float]] = {
    "failed_auth_1m": (-1.10, 0.85), "failed_auth_ratio": (-2.30, 0.70),
    "distinct_src_ips_5m": (0.35, 0.60), "mfa_challenge_rate": (-1.60, 0.65),
    "cred_age_days": (3.60, 0.90), "token_reuse_count": (-1.40, 0.75),
    "login_geo_velocity_kmh": (2.10, 1.00), "impossible_travel_score": (-2.60, 0.60),
    "iam_policy_changes_1h": (-1.70, 0.80), "privilege_delta": (-2.20, 0.70),
    "role_assume_count": (0.20, 0.75), "wildcard_policy_flag": (-3.10, 0.55),
    "new_role_created_flag": (-3.00, 0.55), "service_account_key_created": (-2.40, 0.65),
    "admin_api_call_ratio": (-1.90, 0.70), "api_calls_1m": (2.45, 0.75),
    "api_error_rate": (-2.10, 0.65), "rare_api_ratio": (-2.00, 0.70),
    "describe_list_ratio": (-0.85, 0.65), "control_plane_entropy": (0.95, 0.45),
    "user_agent_rarity": (-1.85, 0.70), "egress_bytes_5m": (10.60, 1.15),
    "ingress_bytes_5m": (10.90, 1.10), "egress_dest_entropy": (0.80, 0.45),
    "distinct_dst_ports": (0.90, 0.65), "new_external_dst_ratio": (-2.15, 0.70),
    "dns_txt_query_rate": (-1.95, 0.75), "conn_fanout": (1.05, 0.70),
    "cpu_util": (-0.95, 0.70), "cpu_steal": (-2.70, 0.60), "mem_util": (-0.45, 0.60),
    "proc_spawn_rate": (0.85, 0.70), "container_exec_count": (-1.80, 0.75),
    "crypto_lib_calls": (0.60, 0.80), "object_read_ops_5m": (1.70, 0.85),
    "object_bytes_read": (11.20, 1.20), "sensitive_bucket_access": (-1.90, 0.80),
    "kms_decrypt_calls": (0.30, 0.80), "cron_task_changes": (-2.35, 0.70),
    "startup_script_mods": (-2.80, 0.65), "ssh_key_additions": (-2.60, 0.65),
    "log_deletion_events": (-3.20, 0.55),
}

# --- per-class telemetry signatures, in latent sigma units ------------------
# Families deliberately overlap between classes; see the module docstring.
_SIGNATURES: dict[int, dict[str, float]] = {
    1: {  # credential access
        "failed_auth_1m": 2.85, "failed_auth_ratio": 2.95, "distinct_src_ips_5m": 1.95,
        "mfa_challenge_rate": 1.55, "token_reuse_count": 2.10, "impossible_travel_score": 2.25,
        "login_geo_velocity_kmh": 1.70, "api_error_rate": 1.60, "user_agent_rarity": 1.45,
        "cred_age_days": 0.85, "rare_api_ratio": 0.75, "admin_api_call_ratio": 0.40,
    },
    2: {  # privilege escalation
        "iam_policy_changes_1h": 2.90, "privilege_delta": 3.05, "wildcard_policy_flag": 2.60,
        "role_assume_count": 1.95, "new_role_created_flag": 1.70, "admin_api_call_ratio": 2.05,
        "service_account_key_created": 1.55, "rare_api_ratio": 1.40, "api_error_rate": 0.95,
        "describe_list_ratio": 0.80, "control_plane_entropy": 0.70,
    },
    3: {  # lateral movement
        "conn_fanout": 2.90, "distinct_dst_ports": 2.30, "container_exec_count": 2.05,
        "role_assume_count": 1.60, "proc_spawn_rate": 1.55, "control_plane_entropy": 1.35,
        "ssh_key_additions": 0.95, "describe_list_ratio": 1.25, "rare_api_ratio": 0.90,
        "ingress_bytes_5m": 0.60, "user_agent_rarity": 0.55,
    },
    4: {  # data exfiltration
        "egress_bytes_5m": 3.00, "object_bytes_read": 2.85, "object_read_ops_5m": 2.55,
        "sensitive_bucket_access": 2.60, "kms_decrypt_calls": 1.90,
        "egress_dest_entropy": 1.70, "new_external_dst_ratio": 1.95,
        "dns_txt_query_rate": 1.15, "distinct_dst_ports": 0.65, "cpu_util": 0.45,
    },
    5: {  # cryptojacking
        "cpu_util": 3.05, "crypto_lib_calls": 2.95, "cpu_steal": 2.20, "mem_util": 1.65,
        "proc_spawn_rate": 1.45, "container_exec_count": 0.95, "conn_fanout": 0.70,
        "egress_bytes_5m": 0.55, "distinct_dst_ports": -0.60, "api_calls_1m": -0.45,
    },
    6: {  # denial of service
        "api_calls_1m": 3.10, "ingress_bytes_5m": 2.80, "api_error_rate": 2.55,
        "distinct_src_ips_5m": 2.45, "cpu_util": 1.85, "mem_util": 1.50,
        "conn_fanout": 1.40, "cpu_steal": 1.10, "control_plane_entropy": -0.75,
        "describe_list_ratio": -0.55,
    },
    7: {  # persistence / backdoor
        "cron_task_changes": 2.85, "startup_script_mods": 2.90, "ssh_key_additions": 2.65,
        "log_deletion_events": 2.70, "new_role_created_flag": 1.75,
        "service_account_key_created": 1.85, "iam_policy_changes_1h": 1.20,
        "privilege_delta": 0.85, "proc_spawn_rate": 0.70, "user_agent_rarity": 0.60,
    },
}

N_ARCHETYPES = 16


def _signature_matrix() -> np.ndarray:
    """(n_classes, n_features) latent shift matrix."""
    mu = np.zeros((N_CLASSES, N_FEATURES), dtype=np.float32)
    for cls, sig in _SIGNATURES.items():
        for feat, shift in sig.items():
            mu[cls, FEATURE_INDEX[feat]] = shift
    return mu


def _mixing_matrix(rng: np.random.Generator) -> np.ndarray:
    """Identity plus within/cross-family coupling, so columns are correlated."""
    m = np.eye(N_FEATURES, dtype=np.float32)
    fam = np.array([FEATURES[i].family for i in range(N_FEATURES)])
    for i in range(N_FEATURES):
        same = np.flatnonzero(fam == fam[i])
        same = same[same != i]
        if same.size:
            picks = rng.choice(same, size=min(3, same.size), replace=False)
            m[picks, i] += rng.uniform(0.12, 0.34, picks.size).astype(np.float32)
        cross = rng.choice(N_FEATURES, size=2, replace=False)
        m[cross, i] += rng.uniform(0.04, 0.13, 2).astype(np.float32)
    m /= np.linalg.norm(m, axis=0, keepdims=True)
    return m


def _archetypes(rng: np.random.Generator) -> np.ndarray:
    """Behavioural profiles for assets — busy nodes look mildly attack-like."""
    a = rng.normal(0.0, 0.62, size=(N_ARCHETYPES, N_FEATURES)).astype(np.float32)
    a[0] *= 0.25  # a quiet, well-behaved baseline profile
    return a


class TelemetrySynthesiser:
    """Turns (class, node) pairs into 42-dimensional log records."""

    def __init__(self, rng: np.random.Generator, node_type: np.ndarray, cfg) -> None:
        self.rng = rng
        self.mu = _signature_matrix()
        self.mix = _mixing_matrix(rng)
        self.arch = _archetypes(rng)
        self.separability = float(cfg["separability"])
        self.stealth_fraction = float(cfg["stealth_fraction"])
        self.stealth_amplitude = float(cfg["stealth_amplitude"])
        self.archetype_amplitude = float(cfg.get("archetype_amplitude", 0.85))
        self.node_gain_sigma = float(cfg.get("node_gain_sigma", 0.30))

        self.base = np.array([_BASE[n][0] for n in FEATURE_NAMES], dtype=np.float32)
        self.spread = np.array([_BASE[n][1] for n in FEATURE_NAMES], dtype=np.float32)
        self.kinds = [f.kind for f in FEATURES]

        # Archetype assignment is correlated with asset type: a bucket behaves
        # like other buckets, so per-node baselines are not pure noise.
        n_nodes = node_type.shape[0]
        bias = (node_type.astype(np.int64) * 1.37).astype(np.int64)
        self.node_arch = ((bias + rng.integers(0, N_ARCHETYPES, n_nodes)) % N_ARCHETYPES).astype(np.int8)
        self.node_gain = rng.lognormal(0.0, self.node_gain_sigma, n_nodes).astype(np.float32)

    def synthesise(self, labels: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (features, stealth_mask) for a chunk of records."""
        n = labels.shape[0]
        rng = self.rng

        amp = np.ones(n, dtype=np.float32)
        stealth = np.zeros(n, dtype=bool)
        attack = labels != BENIGN
        if attack.any():
            draw = rng.random(n) < self.stealth_fraction
            stealth = attack & draw
            amp[stealth] = self.stealth_amplitude
            # Even loud attacks vary in intensity.
            amp[attack & ~stealth] *= rng.uniform(0.78, 1.30, int((attack & ~stealth).sum())).astype(np.float32)

        z = rng.standard_normal((n, N_FEATURES)).astype(np.float32)
        z += self.mu[labels] * (amp[:, None] * self.separability)
        z += self.arch[self.node_arch[nodes]] * self.archetype_amplitude
        z = z @ self.mix
        z *= self.spread[None, :] * self.node_gain[nodes][:, None]
        z += self.base[None, :]

        return self._to_marginals(z, rng), stealth

    def _to_marginals(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.empty_like(z)
        for j, kind in enumerate(self.kinds):
            col = z[:, j]
            if kind == "count":
                rate = np.logaddexp(0.0, col).astype(np.float64)  # softplus
                out[:, j] = rng.poisson(np.clip(rate, 0, 5.0e4)).astype(np.float32)
            elif kind == "ratio":
                out[:, j] = 1.0 / (1.0 + np.exp(-col))
            elif kind == "bytes":
                out[:, j] = np.exp(np.clip(col, 0.0, 26.0))
            elif kind == "score":
                out[:, j] = 1.0 / (1.0 + np.exp(-col))
            elif kind == "flag":
                out[:, j] = (rng.random(col.shape[0]) < 1.0 / (1.0 + np.exp(-col))).astype(np.float32)
            else:  # gauge
                out[:, j] = np.maximum(col, 0.0)
        return out


def allocate_class_counts(n_records: int) -> np.ndarray:
    """Per-class record budget from the taxonomy's prevalence table."""
    prev = np.array([c.prevalence for c in CLASSES], dtype=np.float64)
    prev /= prev.sum()
    counts = np.floor(prev * n_records).astype(np.int64)
    counts[BENIGN] += n_records - counts.sum()
    return counts


def allocate_records_to_steps(
    step_labels: np.ndarray, class_counts: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Spread each attack class's record budget over that class's campaign steps.

    Every step gets at least one record; the remainder is distributed with a
    heavy-tailed weighting so burst sizes vary the way real alert storms do.
    """
    per_step = np.zeros(step_labels.shape[0], dtype=np.int64)
    for cls in ATTACK_CLASSES:
        idx = np.flatnonzero(step_labels == cls)
        budget = int(class_counts[cls])
        if idx.size == 0 or budget <= 0:
            continue
        if budget <= idx.size:
            per_step[idx[:budget]] = 1
            continue
        per_step[idx] = 1
        remaining = budget - idx.size
        w = rng.lognormal(0.0, 0.85, idx.size)
        w /= w.sum()
        extra = np.floor(w * remaining).astype(np.int64)
        short = remaining - extra.sum()
        if short > 0:
            # np.add.at, not `extra[picks] += 1`: with replacement the plain
            # in-place add applies a repeated index only once, which silently
            # under-fills the class budget.
            np.add.at(extra, rng.choice(idx.size, size=short, replace=True), 1)
        per_step[idx] += extra
    return per_step
