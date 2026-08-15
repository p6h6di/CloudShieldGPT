"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { AgentPanel } from "@/components/AgentPanel";
import { DecisionLadder } from "@/components/DecisionLadder";
import { Badge, BarRow, Empty, KeyValue, Panel } from "@/components/ui";
import { getIncident, reportMarkdownUrl } from "@/lib/api";
import type { IncidentReport } from "@/lib/types";
import {
  assetGlyph,
  bandColor,
  classColor,
  commas,
  decisionColor,
  ms,
  pct,
} from "@/lib/format";

const STAGE_COLORS: Record<string, string> = {
  detection_ms: "#22d3ee",
  graph_ms: "#60a5fa",
  prediction_ms: "#a78bfa",
  retrieval_ms: "#34d399",
  agents_ms: "#fbbf24",
  response_ms: "#fb7185",
};

export default function IncidentPage() {
  const { id } = useParams<{ id: string }>();
  const [report, setReport] = useState<IncidentReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getIncident(id)
      .then((r) => !cancelled && setReport(r))
      .catch(() => !cancelled && setError("This incident is no longer in the service buffer."));
    return () => {
      cancelled = true;
    };
  }, [id]);

  if (error)
    return (
      <Panel title={id}>
        <Empty>
          {error}{" "}
          <Link href="/incidents" className="ml-1 text-accent underline">
            back to incidents
          </Link>
        </Empty>
      </Panel>
    );

  if (!report)
    return (
      <Panel title={id} hint="loading report…">
        <div className="sweep relative h-24 overflow-hidden rounded-lg bg-[#0c1526]" />
      </Panel>
    );

  const r = report;
  const band = bandColor(r.severity_band);
  const stages = Object.entries(r.latency).filter(([k]) => k !== "total_ms");
  const totalMs = r.latency.total_ms ?? stages.reduce((a, [, v]) => a + v, 0);
  const maxAttribution = Math.max(...r.evidence.map((e) => Math.abs(e.attribution)), 0.001);

  return (
    <>
      {/* --- header ------------------------------------------------------ */}
      <div className="panel relative mb-4 overflow-hidden p-5">
        <div
          className="absolute inset-x-0 top-0 h-[2px]"
          style={{ background: `linear-gradient(90deg, ${band}, transparent 70%)` }}
        />
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <Link href="/incidents" className="label transition-colors hover:text-accent">
                ← incidents
              </Link>
              <span className="num text-[13px] text-mute">{r.incident_id}</span>
              {r.stealth_record && <Badge color="var(--violet)">stealth record</Badge>}
              <Badge color={band}>{r.severity_band}</Badge>
              <Badge color={decisionColor(r.decision)} solid={r.autonomous}>
                {r.decision.replace(/_/g, " ")}
              </Badge>
            </div>
            <h1
              className="mt-2 flex items-center gap-2.5 text-[24px] font-semibold tracking-tight"
              style={{ color: classColor(r.threat_class) }}
            >
              <span className="num">{assetGlyph(r.affected_asset.asset_type)}</span>
              {r.threat_class}
              <span className="num text-[15px] font-normal text-dim">
                on {r.affected_asset.asset_type}#{r.affected_asset.node_id}
              </span>
            </h1>
            <p className="mt-2 max-w-4xl text-[14px] leading-relaxed text-dim">{r.summary}</p>
          </div>

          <div className="flex shrink-0 items-center gap-5">
            <HeadNumber label="severity" value={r.severity.toFixed(2)} color={band} />
            <HeadNumber
              label="fused conf"
              value={r.fused_confidence !== null ? pct(r.fused_confidence, 1) : "—"}
              color="var(--accent)"
            />
            <HeadNumber label="latency" value={ms(totalMs)} color="var(--accent2)" />
            <a
              href={reportMarkdownUrl(r.incident_id)}
              target="_blank"
              rel="noreferrer"
              className="num rounded-lg border border-line px-3 py-2 text-[12.5px] text-dim transition-colors hover:border-accent/60 hover:text-accent"
            >
              ↓ markdown
            </a>
          </div>
        </div>

        <div className="num mt-4 flex flex-wrap gap-x-6 gap-y-1.5 border-t border-line/60 pt-3 text-[12px] text-mute">
          <span>event {r.event_time.replace("T", " ").replace("+00:00", "Z")}</span>
          <span>ATT&CK {r.attck_reference}</span>
          <span>tactic {r.tactic}</span>
          <span>classifier {pct(r.detection_confidence, 1)}</span>
          <span>blast radius {r.attack_path.blast_radius}</span>
          <span>compromised {r.attack_path.compromised_assets}</span>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.05fr_1fr]">
        {/* --- left: what the model saw ---------------------------------- */}
        <div className="flex flex-col gap-4">
          <Panel
            title="Evidence"
            hint="gradient × input attribution over the 42 telemetry features"
          >
            <div className="space-y-3">
              {r.evidence.map((e) => (
                <BarRow
                  key={e.feature}
                  label={
                    <span className="flex items-center gap-1.5">
                      <span className="num">{e.feature}</span>
                      <Badge color="var(--text-mute)">{e.family}</Badge>
                    </span>
                  }
                  value={Math.abs(e.attribution)}
                  max={maxAttribution}
                  display={`${e.value.toLocaleString(undefined, { maximumFractionDigits: 3 })} ${e.unit}`}
                  color={e.z_score >= 2 ? "var(--rose)" : e.z_score >= 1 ? "var(--amber)" : "var(--accent)"}
                  sub={
                    <>
                      z {e.z_score >= 0 ? "+" : ""}
                      {e.z_score.toFixed(2)}σ · attribution {e.attribution.toFixed(4)} · {e.description}
                    </>
                  }
                />
              ))}
            </div>
          </Panel>

          <Panel title="Classifier distribution" hint="8-way softmax over the taxonomy">
            <div className="space-y-2.5">
              {Object.entries(r.class_distribution)
                .sort((a, b) => b[1] - a[1])
                .map(([label, p]) => (
                  <BarRow
                    key={label}
                    label={label}
                    value={p}
                    display={pct(p, 2)}
                    color={classColor(label)}
                  />
                ))}
            </div>
          </Panel>

          <Panel title="Affected asset">
            <div className="space-y-1">
              <KeyValue k="node" v={`${r.affected_asset.asset_type}#${r.affected_asset.node_id}`} />
              <KeyValue k="tier" v={String(r.affected_asset.tier)} />
              <KeyValue k="criticality" v={r.affected_asset.criticality.toFixed(3)} />
              <KeyValue k="exposure" v={r.affected_asset.exposure.toFixed(3)} />
              <KeyValue k="degree" v={commas(r.affected_asset.degree)} />
            </div>
            <div className="mt-3">
              <div className="label mb-1.5">neighbourhood</div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(r.affected_asset.neighbour_types).map(([t, n]) => (
                  <span
                    key={t}
                    className="num rounded-md border border-line px-2 py-1 text-[12px] text-dim"
                  >
                    {assetGlyph(t)} {t} <span className="text-text">{n}</span>
                  </span>
                ))}
              </div>
            </div>
          </Panel>

          <Panel title="Attack path" hint="DAEG chain leading to this event">
            <AttackChain
              assets={r.attack_path.assets}
              tactics={r.attack_path.tactics}
              terminal={r.affected_asset.node_id}
            />
            <div className="mt-3 grid grid-cols-3 gap-2">
              <MiniStat label="chain length" value={String(r.attack_path.length)} />
              <MiniStat label="blast radius" value={String(r.attack_path.blast_radius)} />
              <MiniStat
                label="compromised"
                value={String(r.attack_path.compromised_assets)}
              />
            </div>
          </Panel>
          <Panel title="Pipeline latency" hint={`${ms(totalMs)} end to end`}>
            <div className="flex overflow-hidden rounded-full" style={{ height: 12 }}>
              {stages.map(([k, v]) => (
                <div
                  key={k}
                  title={`${k.replace("_ms", "")}: ${ms(v)}`}
                  style={{
                    width: `${(v / (totalMs || 1)) * 100}%`,
                    background: STAGE_COLORS[k] ?? "#3f5a86",
                  }}
                />
              ))}
            </div>
            <div className="mt-3 grid grid-cols-2 gap-x-5 gap-y-1.5 sm:grid-cols-3">
              {stages.map(([k, v]) => (
                <div key={k} className="flex items-center gap-2">
                  <span
                    className="h-2 w-2 shrink-0 rounded-sm"
                    style={{ background: STAGE_COLORS[k] ?? "#3f5a86" }}
                  />
                  <span className="flex-1 truncate text-[12px] text-dim">
                    {k.replace("_ms", "")}
                  </span>
                  <span className="num text-[12px] text-mute">{v.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </Panel>

          {r.references.length > 0 && (
            <Panel
              title="Graph-RAG retrieval"
              hint="technique cards matched to this event, with their mitigations"
            >
              <div className="space-y-2.5">
                {r.references.map((ref) => (
                  <details
                    key={ref.technique_id}
                    className="group rounded-lg border border-line px-3 py-2.5"
                  >
                    <summary className="flex cursor-pointer items-center gap-2.5 text-[13.5px]">
                      <span className="num font-semibold text-accent">{ref.technique_id}</span>
                      <span className="flex-1 truncate">{ref.name}</span>
                      <span className="label">{ref.tactic}</span>
                    </summary>
                    <ul className="mt-2 space-y-1.5 border-t border-line/60 pt-2">
                      {ref.mitigations.map((m, i) => (
                        <li key={i} className="flex gap-2 text-[12.5px] text-dim">
                          <span className="text-accent2">✓</span>
                          <span>{m}</span>
                        </li>
                      ))}
                    </ul>
                  </details>
                ))}
              </div>
            </Panel>
          )}
        </div>

        {/* --- right: what the system decided ---------------------------- */}
        <div className="flex flex-col gap-4">
          <Panel
            title="Predicted next move"
            hint={`GNN over reachable assets · ${commas(r.prediction.historical_support)} historical observations of this pattern`}
          >
            {r.prediction.next_targets.length ? (
              <div className="space-y-3">
                {r.prediction.next_targets.map((m, i) => (
                  <BarRow
                    key={m.node_id}
                    label={
                      <span className="flex items-center gap-1.5">
                        <span className="num">
                          {assetGlyph(m.asset_type)} {m.asset_type}#{m.node_id}
                        </span>
                        {i === 0 && <Badge color="var(--amber)">most likely</Badge>}
                      </span>
                    }
                    value={m.probability}
                    max={Math.max(...r.prediction.next_targets.map((t) => t.probability))}
                    display={pct(m.probability, 1)}
                    color={i === 0 ? "var(--amber)" : "var(--blue)"}
                    sub={`via ${m.edge_type} · criticality ${m.criticality.toFixed(2)}`}
                  />
                ))}
              </div>
            ) : (
              <Empty>no reachable candidates</Empty>
            )}

            {r.prediction.likely_next_tactics.length > 0 && (
              <div className="mt-4">
                <div className="label mb-2">likely next tactic</div>
                <div className="flex flex-wrap gap-2">
                  {r.prediction.likely_next_tactics.map((t) => (
                    <span
                      key={t.tactic}
                      className="num rounded-lg border px-2.5 py-1.5 text-[12.5px]"
                      style={{
                        borderColor: `color-mix(in srgb, ${classColor(t.tactic)} 40%, transparent)`,
                        color: classColor(t.tactic),
                      }}
                    >
                      {t.tactic} <span className="text-dim">{pct(t.probability, 0)}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </Panel>

          <AgentPanel
            findings={r.agent_analysis}
            consensus={r.consensus}
            backend={r.analysis_backend}
          />

          <div className="grid gap-4 md:grid-cols-2">
            <Panel title="Decision ladder">
              <DecisionLadder decision={r.decision} />
              <ul className="mt-3 space-y-1.5">
                {r.decision_rationale.map((line, i) => (
                  <li key={i} className="flex gap-2 text-[12.5px] leading-relaxed text-dim">
                    <span className="text-accent">▸</span>
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </Panel>

            <Panel title="Recommended controls" hint="ranked by the planning agent">
              <ol className="space-y-1.5">
                {r.recommended_actions.map((a, i) => {
                  const executed = r.autonomous_response?.action === a;
                  return (
                    <li
                      key={a}
                      className="num flex items-center gap-2.5 rounded-lg border px-2.5 py-2 text-[13px]"
                      style={{
                        borderColor: executed ? "var(--rose)" : "var(--line)",
                        background: executed ? "#fb718514" : "transparent",
                      }}
                    >
                      <span className="label w-4">{i + 1}</span>
                      <span className="flex-1">{a}</span>
                      {executed && <Badge color="var(--rose)">executed</Badge>}
                    </li>
                  );
                })}
              </ol>
            </Panel>
          </div>

          {r.autonomous_response && (
            <Panel
              title="Autonomous response"
              hint="duelling double-DQN over 10 mitigation controls"
              right={<Badge color="var(--rose)" solid>{r.autonomous_response.action}</Badge>}
            >
              <p className="mb-3 text-[13.5px] leading-relaxed text-dim">
                {r.autonomous_response.rationale}
              </p>
              <div className="mb-3 grid grid-cols-3 gap-2">
                <MiniStat
                  label="expected containment"
                  value={pct(r.autonomous_response.expected_containment, 0)}
                />
                <MiniStat
                  label="disruption cost"
                  value={r.autonomous_response.disruption_cost.toFixed(2)}
                />
                <MiniStat label="target" value={`#${r.autonomous_response.target_node}`} />
              </div>
              <div className="label mb-2">action Q-values</div>
              <div className="space-y-2">
                {Object.entries(r.autonomous_response.q_values)
                  .sort((a, b) => b[1] - a[1])
                  .map(([action, q]) => {
                    const chosen = action === r.autonomous_response!.action;
                    const values = Object.values(r.autonomous_response!.q_values);
                    const lo = Math.min(...values);
                    const hi = Math.max(...values);
                    return (
                      <BarRow
                        key={action}
                        label={action}
                        value={q - lo}
                        max={hi - lo || 1}
                        display={q.toFixed(3)}
                        color={chosen ? "var(--rose)" : "#3f5a86"}
                      />
                    );
                  })}
              </div>
            </Panel>
          )}

        </div>
      </div>
    </>
  );
}

function HeadNumber({
  label,
  value,
  color,
}: {
  label: string;
  value: string;
  color: string;
}) {
  return (
    <div className="text-right">
      <div className="label">{label}</div>
      <div className="num text-[22px] leading-tight font-semibold" style={{ color }}>
        {value}
      </div>
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-line bg-[#0a1120] px-2.5 py-2">
      <div className="label">{label}</div>
      <div className="num mt-0.5 text-[15px] font-semibold">{value}</div>
    </div>
  );
}

/**
 * Asset chain. Each hop carries the tactic observed *at* that asset, so the
 * first tactic is never dropped; the last hop is the asset under analysis.
 */
function AttackChain({
  assets,
  tactics,
  terminal,
}: {
  assets: number[];
  tactics: string[];
  terminal: number;
}) {
  if (!assets.length) return <Empty>single-event incident, no chain</Empty>;
  const last = assets.length - 1;
  return (
    <div className="flex flex-wrap items-stretch gap-1.5">
      {assets.map((a, i) => {
        const isEnd = a === terminal || i === last;
        const tactic = tactics[i];
        return (
          <span key={`${a}-${i}`} className="flex items-stretch gap-1.5">
            <span
              className="rounded-lg border px-2.5 py-1.5"
              style={{
                borderColor: isEnd
                  ? "color-mix(in srgb, var(--rose) 50%, transparent)"
                  : "var(--line)",
                background: isEnd ? "#fb718514" : "transparent",
              }}
            >
              <span
                className="num block text-[12.5px]"
                style={{ color: isEnd ? "var(--rose)" : "var(--text-dim)" }}
              >
                #{a}
              </span>
              {tactic && (
                <span
                  className="block text-[10.5px] whitespace-nowrap"
                  style={{ color: classColor(tactic) }}
                >
                  {tactic}
                </span>
              )}
            </span>
            {i < last && (
              <span className="self-center text-mute" aria-hidden>
                →
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}
