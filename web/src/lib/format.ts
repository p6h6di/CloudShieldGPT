/** Presentation helpers shared across the console. */

export const pct = (v: number, digits = 1) =>
  `${(v * 100).toFixed(digits)}%`;

export const compact = (v: number) =>
  new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(v);

export const commas = (v: number) => new Intl.NumberFormat("en").format(v);

export const ms = (v: number) => `${v.toFixed(v < 10 ? 2 : 1)} ms`;

export const duration = (s: number) => {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
};

export const titleCase = (s: string) =>
  s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

/** Severity band → colour token. */
export const bandColor = (band: string): string =>
  ({
    CRITICAL: "var(--sev-critical)",
    HIGH: "var(--sev-high)",
    MEDIUM: "var(--sev-medium)",
    LOW: "var(--sev-low)",
  })[band.toUpperCase()] ?? "var(--text-dim)";

/** Continuous severity 0..1 → colour, matching the band palette. */
export const severityColor = (v: number): string =>
  v >= 0.85
    ? "var(--sev-critical)"
    : v >= 0.7
      ? "var(--sev-high)"
      : v >= 0.45
        ? "var(--sev-medium)"
        : "var(--sev-low)";

/** The 8-class taxonomy, in the order the model's outputs are indexed. */
export const CLASS_ORDER = [
  "Benign",
  "Credential Access",
  "Privilege Escalation",
  "Lateral Movement",
  "Data Exfiltration",
  "Cryptojacking",
  "Denial of Service",
  "Persistence / Backdoor",
] as const;

/**
 * Result files key classes as SCREAMING_SNAKE and abbreviate some of them
 * (PERSISTENCE for "Persistence / Backdoor"); the live API uses the labels.
 */
export const normalizeClass = (key: string): string => {
  if (CLASS_ORDER.includes(key as (typeof CLASS_ORDER)[number])) return key;
  const flat = key.replace(/_/g, " ").toLowerCase().trim();
  const simplify = (c: string) => c.replace(/[^a-z ]/gi, " ").toLowerCase().replace(/\s+/g, " ").trim();
  return (
    CLASS_ORDER.find((c) => simplify(c) === flat) ??
    CLASS_ORDER.find((c) => simplify(c).startsWith(flat)) ??
    titleCase(flat)
  );
};

/** Stable colour per threat class, used by every chart in the app. */
export const CLASS_COLORS: Record<string, string> = {
  Benign: "#41648c",
  "Credential Access": "#22d3ee",
  "Privilege Escalation": "#a78bfa",
  "Lateral Movement": "#60a5fa",
  "Data Exfiltration": "#fb7185",
  Cryptojacking: "#fbbf24",
  "Denial of Service": "#fb923c",
  "Persistence / Backdoor": "#34d399",
};

export const classColor = (label: string) =>
  CLASS_COLORS[normalizeClass(label)] ?? "#7c8db5";

/** Decision ladder rungs, weakest → strongest. */
export const DECISIONS = [
  "MONITOR",
  "ANALYST_REVIEW",
  "ANALYST_ESCALATION",
  "AUTONOMOUS_RESPONSE",
] as const;

export const decisionColor = (d: string): string =>
  ({
    MONITOR: "#5f8fb0",
    ANALYST_REVIEW: "#22d3ee",
    ANALYST_ESCALATION: "#fbbf24",
    AUTONOMOUS_RESPONSE: "#fb7185",
  })[d] ?? "var(--text-dim)";

/** Glyphs for the eleven cloud asset types in the topology. */
export const ASSET_GLYPH: Record<string, string> = {
  user: "◉",
  role: "◍",
  service_account: "◎",
  api_gateway: "◈",
  function: "λ",
  vm: "▣",
  container: "▤",
  subnet: "⬡",
  bucket: "◪",
  database: "▦",
  key_vault: "⬢",
};

/** Asset tier → colour (0 identity, 1 control, 2 compute, 3 data). */
export const TIER_COLORS = ["#a78bfa", "#22d3ee", "#34d399", "#fbbf24"];
export const TIER_NAMES = ["identity", "control", "compute", "data"];

export const assetGlyph = (t: string) => ASSET_GLYPH[t] ?? "◇";
