"use client";

import type { AgentFinding, Consensus } from "@/lib/types";
import { pct, titleCase } from "@/lib/format";
import { Badge, Panel } from "./ui";

const AGENT_COLOR: Record<string, string> = {
  threat_detection: "#22d3ee",
  forensic_analysis: "#a78bfa",
  policy_generation: "#34d399",
  mitigation_planning: "#fbbf24",
};

const AGENT_GLYPH: Record<string, string> = {
  threat_detection: "◎",
  forensic_analysis: "⌘",
  policy_generation: "§",
  mitigation_planning: "⚑",
};

/** The four collaborating agents, grouped by the phase they run in. */
export function AgentPanel({
  findings,
  consensus,
  backend,
}: {
  findings: AgentFinding[];
  consensus: Consensus | Record<string, never>;
  backend: string | null;
}) {
  const phases = (consensus as Consensus).phases;
  const weights = (consensus as Consensus).weights ?? {};
  const assessment = phases?.assessment ?? ["threat_detection", "forensic_analysis"];

  return (
    <Panel
      title="Multi-agent analysis"
      hint="phase 1 establishes what happened · phase 2 decides what to do, conditioned on phase 1"
      right={
        <Badge color="var(--violet)">
          {(backend ?? "offline").toUpperCase()} reasoner
        </Badge>
      }
    >
      <div className="grid gap-3 lg:grid-cols-2">
        {findings.map((f) => {
          const color = AGENT_COLOR[f.agent] ?? "var(--accent)";
          const phase = assessment.includes(f.agent) ? 1 : 2;
          return (
            <article
              key={f.agent}
              className="rounded-xl border border-line bg-[#0a111f] p-3.5"
              style={{ borderColor: `color-mix(in srgb, ${color} 26%, var(--line))` }}
            >
              <header className="flex items-start gap-2.5">
                <span
                  className="num grid h-8 w-8 shrink-0 place-items-center rounded-lg text-[16px]"
                  style={{ color, background: `color-mix(in srgb, ${color} 13%, transparent)` }}
                >
                  {AGENT_GLYPH[f.agent] ?? "◆"}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <h3 className="truncate text-[14px] font-semibold" style={{ color }}>
                      {titleCase(f.agent)}
                    </h3>
                    <Badge color="var(--text-mute)">phase {phase}</Badge>
                  </div>
                  <p className="label mt-0.5 truncate">{f.role}</p>
                </div>
                <div className="shrink-0 text-right">
                  <div className="num text-[16px] font-semibold" style={{ color }}>
                    {pct(f.confidence, 1)}
                  </div>
                  <div className="label">
                    weight {weights[f.agent] !== undefined ? weights[f.agent].toFixed(2) : "—"}
                  </div>
                </div>
              </header>

              <div className="mt-2.5 mb-2 h-[5px] overflow-hidden rounded-full bg-[#131d33]">
                <div
                  className="h-full rounded-full"
                  style={{
                    width: `${f.confidence * 100}%`,
                    background: color,
                    boxShadow: `0 0 10px -2px ${color}`,
                  }}
                />
              </div>

              <p className="mb-1.5 text-[13px]">
                <span className="label">verdict </span>
                <span className="font-medium">{f.verdict}</span>
              </p>
              <ul className="space-y-1.5">
                {f.reasoning.map((r, i) => (
                  <li key={i} className="flex gap-2 text-[12.5px] leading-relaxed text-dim">
                    <span style={{ color }}>›</span>
                    <span className="min-w-0">{r}</span>
                  </li>
                ))}
              </ul>
            </article>
          );
        })}
      </div>

      {"weighted_confidence" in consensus && (
        <ConsensusStrip consensus={consensus as Consensus} />
      )}
    </Panel>
  );
}

function ConsensusStrip({ consensus }: { consensus: Consensus }) {
  // The orchestrator clips the fused score to [0, 1] before the ladder sees it,
  // so show the value the decision actually used rather than the raw sum.
  const fused = Math.max(
    0,
    Math.min(1, consensus.weighted_confidence + (consensus.adjustment ?? 0)),
  );
  return (
    <div className="mt-4 rounded-xl border border-line bg-[#080e1a] p-3.5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="label">confidence fusion</div>
          <p className="mt-1 text-[12.5px] text-dim">
            weighted mean of the four agents, then adjusted for cross-phase agreement
          </p>
        </div>
        <div className="num flex items-end gap-2 text-[14px]">
          <span className="text-dim">{consensus.weighted_confidence.toFixed(3)}</span>
          <span
            className="text-[13px]"
            style={{
              color: consensus.adjustment >= 0 ? "var(--accent2)" : "var(--rose)",
            }}
          >
            {consensus.adjustment >= 0 ? "+" : ""}
            {consensus.adjustment.toFixed(3)}
          </span>
          <span className="text-mute">→</span>
          <span className="text-[22px] leading-none font-semibold text-accent">
            {fused.toFixed(3)}
          </span>
        </div>
      </div>

      <div className="mt-3 flex overflow-hidden rounded-full" style={{ height: 10 }}>
        {Object.entries(consensus.weights).map(([agent, w]) => (
          <div
            key={agent}
            title={`${titleCase(agent)} · weight ${w.toFixed(2)} · confidence ${pct(
              consensus.per_agent[agent] ?? 0,
              1,
            )}`}
            style={{
              width: `${w * 100}%`,
              background: AGENT_COLOR[agent] ?? "var(--accent)",
              opacity: 0.35 + 0.65 * (consensus.per_agent[agent] ?? 0),
            }}
          />
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
        {Object.entries(consensus.per_agent).map(([agent, c]) => (
          <span key={agent} className="num flex items-center gap-1.5 text-[11.5px] text-mute">
            <span
              className="h-2 w-2 rounded-sm"
              style={{ background: AGENT_COLOR[agent] ?? "var(--accent)" }}
            />
            {titleCase(agent)} {c.toFixed(3)} × {(consensus.weights[agent] ?? 0).toFixed(2)}
          </span>
        ))}
      </div>
    </div>
  );
}
