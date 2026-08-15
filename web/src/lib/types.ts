/** Shapes returned by the CloudShieldGPT++ FastAPI service. */

export interface Status {
  ready: boolean;
  running: boolean;
  speed: number;
  uptime_s: number;
  events_processed: number;
  benign_events: number;
  incidents: number;
  autonomous_actions: number;
  stream_position: number;
  stream_total: number;
  severity: number;
  tracked_assets: number;
  attack_edges: number;
  class_counts: Record<string, number>;
  latency_ms: { mean: number; p95: number; max: number };
  backend: string | null;
  /** Free-tier accounting when a metered LLM backend is in use; {} otherwise. */
  agent_quota?: {
    model?: string;
    requests_per_minute?: number;
    requests_per_day?: number;
    used_this_minute?: number;
    used_today?: number;
    served?: number;
    refused?: number;
    cooling_down_s?: number;
  };
}

export interface PredictedMove {
  node_id: number;
  asset_type: string;
  probability: number;
  criticality: number;
  edge_type: string;
}

export interface IncidentSummary {
  incident_id: string;
  time: number;
  threat_class: string;
  asset: string;
  asset_type: string;
  node_id: number;
  criticality: number;
  severity: number;
  severity_band: string;
  confidence: number;
  fused_confidence: number | null;
  decision: string;
  autonomous: boolean;
  action: string | null;
  path_length: number;
  blast_radius: number;
  next_target: PredictedMove | null;
  top_evidence: string[];
  latency_ms: number;
  stealth: boolean;
}

export interface GraphNode {
  id: number;
  type: string;
  tier: number;
  compromise: number;
  criticality: number;
  exposure: number;
  tactic: string;
  events: number;
  last_seen: number;
}

export interface GraphEdge {
  source: number;
  target: number;
  weight: number;
  transitions: number;
}

export interface GraphSnapshot {
  nodes: GraphNode[];
  edges: GraphEdge[];
  severity: number;
  compromised_assets: number;
}

export interface Evidence {
  feature: string;
  value: number;
  z_score: number;
  attribution: number;
  family: string;
  unit: string;
  description: string;
}

export interface AgentFinding {
  agent: string;
  role: string;
  verdict: string;
  confidence: number;
  reasoning: string[];
  evidence: Record<string, unknown>;
}

export interface Consensus {
  weighted_confidence: number;
  adjustment: number;
  per_agent: Record<string, number>;
  weights: Record<string, number>;
  agents_asserting: string[];
  phases: { assessment: string[]; response: string[] };
}

export interface AutonomousResponse {
  action: string;
  action_index: number;
  q_values: Record<string, number>;
  confidence: number;
  expected_containment: number;
  disruption_cost: number;
  target_node: number;
  rationale: string;
}

export interface IncidentReport {
  incident_id: string;
  generated_at: string;
  event_time: string;
  severity: number;
  severity_band: string;
  threat_class: string;
  attck_reference: string;
  tactic: string;
  decision: string;
  autonomous: boolean;
  fused_confidence: number | null;
  detection_confidence: number;
  summary: string;
  affected_asset: {
    node_id: number;
    asset_type: string;
    tier: number;
    criticality: number;
    exposure: number;
    degree: number;
    neighbour_types: Record<string, number>;
  };
  class_distribution: Record<string, number>;
  evidence: Evidence[];
  attack_path: {
    assets: number[];
    tactics: string[];
    length: number;
    blast_radius: number;
    compromised_assets: number;
  };
  prediction: {
    next_targets: PredictedMove[];
    likely_next_tactics: { tactic: string; probability: number }[];
    historical_support: number;
  };
  agent_analysis: AgentFinding[];
  consensus: Consensus | Record<string, never>;
  decision_rationale: string[];
  recommended_actions: string[];
  autonomous_response: AutonomousResponse | null;
  references: {
    technique_id: string;
    name: string;
    tactic: string;
    mitigations: string[];
  }[];
  latency: Record<string, number>;
  analysis_backend: string | null;
  stealth_record: boolean;
}

export interface ClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface SplitMetrics {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_precision: number;
  macro_recall: number;
  fpr: number;
  balanced_accuracy: number;
  attack_detection: {
    precision: number;
    recall: number;
    f1: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  };
  per_class: Record<string, ClassMetrics>;
  confusion_matrix: number[][];
  n: number;
  stealth: { accuracy: number; n: number };
  clear: { accuracy: number; n: number };
}

export interface ModelBlock {
  label: string;
  train: {
    history: { epoch: number; [k: string]: number }[];
    best_epoch: number;
    train_seconds: number;
    n_params: number;
    n_train: number;
  };
  threshold: number;
  test_argmax: SplitMetrics;
  test_calibrated: SplitMetrics;
  val_calibrated: SplitMetrics;
}

export interface RankMetrics {
  "hit@1": number;
  "hit@3": number;
  "hit@5": number;
  mrr: number;
  mean_rank: number;
  n: number;
}

export interface PolicyMetrics {
  mean_reward: number;
  containment_rate: number;
  mean_damage: number;
  mean_disruption: number;
  mean_steps: number;
  episodes: number;
}

export interface ScalingRow {
  nodes: number;
  edges: number;
  decision_ms: Record<string, number>;
  episode_s: Record<string, number>;
  max_decision_s: number;
  within_target: boolean;
  containment_rate: number;
  mean_reward: number;
}

export interface Evaluation {
  paper_targets: {
    accuracy: number;
    macro_f1: number;
    fpr: number;
    response_latency_s: number;
    max_latency_10k_nodes_s: number;
  };
  dataset: {
    seed: number;
    records: number;
    features: number;
    classes: number;
    seq_len: number;
    graph: {
      nodes: number;
      edges: number;
      mean_degree: number;
      max_degree: number;
      isolated_nodes: number;
      node_type_counts: Record<string, number>;
      edge_type_counts: Record<string, number>;
    };
    campaigns: { count: number; steps: number; mean_steps: number };
    class_distribution: Record<string, number>;
    attack_fraction: number;
    stealth_records: number;
    stealth_fraction_of_attacks: number;
    splits: Record<
      string,
      { records: number; fraction: number; class_counts: Record<string, number> }
    >;
    dataset_config: Record<string, unknown>;
  };
  end_to_end: {
    events_replayed: number;
    incidents_raised: number;
    benign_passed_through: number;
    incident_rate: number;
    autonomous_responses: number;
    decisions: Record<string, number>;
    incident_class_accuracy: number;
    stage_latency_ms: Record<string, Record<string, number>>;
    per_event_ms: Record<string, number>;
    throughput_events_per_s: number;
    incident_latency_s: { mean: number; p95: number; max: number };
    agent_backend: string;
  };
}

export interface Metrics {
  detection?: Record<string, ModelBlock>;
  prediction?: {
    test_gnn: RankMetrics;
    test_gnn_rag: RankMetrics;
    rag_only: RankMetrics;
    random_baseline: RankMetrics;
    oracle_ceiling: RankMetrics;
    knowledge_base_cards: number;
    campaign_memory_observations: number;
    n_params: number;
    train_seconds: number;
    moves: Record<string, number>;
    history: { epoch: number; mrr: number; "hit@1": number }[];
  };
  response?: {
    policy_comparison: Record<string, PolicyMetrics | number>;
    scaling: ScalingRow[];
    training: { history: unknown[]; episodes: number; train_seconds: number };
  };
  evaluation?: Evaluation;
}

/** Free-tier accounting, shared by the agent backend and the assistant. */
export interface Quota {
  model?: string;
  requests_per_minute?: number;
  requests_per_day?: number;
  used_this_minute?: number;
  used_today?: number;
  served?: number;
  refused?: number;
  cooling_down_s?: number;
}

export interface ChatInfo {
  available: boolean;
  /** Why the assistant is unavailable — shown verbatim, never guessed at. */
  reason: string;
  model: string | null;
  quota: Quota;
  suggestions: string[];
  tools: string[];
  sessions: number;
}

/** One read the assistant performed against live state to answer a question. */
export interface ChatToolCall {
  name: string;
  args: Record<string, unknown>;
  summary: string;
  ms: number;
}

/** Server-sent event frames from POST /api/chat/stream. */
export type ChatEvent =
  | { type: "start"; session_id: string }
  | ({ type: "tool" } & ChatToolCall)
  | { type: "delta"; text: string }
  | {
      type: "done";
      session_id: string;
      reply: string;
      tools_used: ChatToolCall[];
      quota: Quota;
      turns: number;
    }
  | { type: "error"; message: string };

export interface ChatMessage {
  role: "user" | "assistant";
  text: string;
  tools?: ChatToolCall[];
  error?: boolean;
  pending?: boolean;
}

export interface StreamFrame {
  status: Status;
  incidents: IncidentSummary[];
  graph?: GraphSnapshot;
}
