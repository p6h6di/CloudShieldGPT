"use client";

import Link from "next/link";
import { useMemo } from "react";
import { AttackGraph } from "@/components/AttackGraph";
import { Gauge, Sparkline, StackedBar } from "@/components/charts";
import { IncidentFeed } from "@/components/IncidentFeed";
import { useLiveContext } from "@/components/LiveProvider";
import { StreamControls } from "@/components/StreamControls";
import { Badge, Empty, Panel, PageTitle, StatTile } from "@/components/ui";
import { classColor, commas, decisionColor, ms, pct, severityColor } from "@/lib/format";

export default function OperationsPage() {
  const { status, incidents, graph, history, connection } = useLiveContext();

  const classParts = useMemo(() => {
    const counts = status?.class_counts ?? {};
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([label, value]) => ({ label, value, color: classColor(label) }));
  }, [status]);

  const decisions = useMemo(() => {
    const acc: Record<string, number> = {};
    incidents.forEach((i) => (acc[i.decision] = (acc[i.decision] ?? 0) + 1));
    return acc;
  }, [incidents]);

  // Throughput reads better than the cumulative counter: one point per frame,
  // differenced and normalised to events per second.
  const throughput = useMemo(
    () =>
      history.slice(1).map((h, i) => {
        const prev = history[i];
        const dt = Math.max(0.25, (h.t - prev.t) / 1000);
        return Math.max(0, (h.events - prev.events) / dt);
      }),
    [history],
  );

  // status.incidents is the size of the service's 250-deep ring buffer, not a
  // running total; class_counts is cumulative, so it is the honest denominator.
  const raised = useMemo(() => {
    const sum = Object.values(status?.class_counts ?? {}).reduce((a, b) => a + b, 0);
    return sum || status?.incidents || 0;
  }, [status]);

  const detectionRate = status ? raised / Math.max(1, status.events_processed) : 0;
  const quota =
    status?.agent_quota && Object.keys(status.agent_quota).length ? status.agent_quota : null;
  const sev = status?.severity ?? 0;

  return (
    <>
      <PageTitle
        title="Operations Console"
        subtitle="Held-out test telemetry replayed through the full pipeline in chronological order — detection, graph fusion, prediction, multi-agent analysis and autonomous response, live."
        right={<StreamControls status={status} />}
      />

      {connection === "offline" && (
        <div className="panel mb-4 border-rose/40 p-4 text-[14px]">
          <span className="font-semibold text-rose">Backend unreachable.</span>{" "}
          <span className="text-dim">
            Start the pipeline service with{" "}
            <code className="num rounded bg-[#111c30] px-1.5 py-0.5 text-[13px]">
              .venv/bin/python -m cloudshield.api.server
            </code>{" "}
            and this console will reconnect on its own.
          </span>
        </div>
      )}

      {/* --- KPI row ---------------------------------------------------- */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile
          label="events processed"
          value={status ? commas(status.events_processed) : "—"}
          sub={
            status
              ? `${commas(status.benign_events)} benign · ${pct(detectionRate, 1)} escalated${
                  throughput.length
                    ? ` · ${throughput[throughput.length - 1].toFixed(0)}/s`
                    : ""
                }`
              : undefined
          }
          visual={<Sparkline data={throughput} color="var(--accent)" height={30} min={0} />}
        />
        <StatTile
          label="incidents raised"
          value={status ? commas(raised) : "—"}
          accent="var(--amber)"
          sub={
            <span className="flex flex-wrap items-center gap-1.5">
              <span className="label">last {incidents.length}:</span>
              {Object.entries(decisions)
                .sort((a, b) => b[1] - a[1])
                .slice(0, 3)
                .map(([d, n]) => (
                  <Badge key={d} color={decisionColor(d)}>
                    {d.split("_")[0].toLowerCase()} {n}
                  </Badge>
                ))}
            </span>
          }
        />
        <StatTile
          label="autonomous actions"
          value={status ? commas(status.autonomous_actions) : "—"}
          accent="var(--rose)"
          sub={
            status
              ? `${pct(Math.min(1, status.autonomous_actions / Math.max(1, raised)), 0)} of incidents contained without an analyst`
              : undefined
          }
        />
        <StatTile
          label="end-to-end latency"
          value={status ? status.latency_ms.p95.toFixed(1) : "—"}
          unit="ms p95"
          accent="var(--accent2)"
          sub={
            status
              ? `mean ${ms(status.latency_ms.mean)} · max ${ms(status.latency_ms.max)}`
              : undefined
          }
          visual={
            <Sparkline
              data={history.map((h) => h.latency)}
              color="var(--accent2)"
              height={30}
            />
          }
        />
      </div>

      {/* --- graph + posture ------------------------------------------- */}
      <div className="mt-4 grid gap-4 xl:grid-cols-[1.55fr_1fr]">
        <Panel
          title="Dynamic Attack Evolution Graph"
          hint="compromised assets on tier rings · edges are observed attacker transitions"
          bodyClass="p-0"
          right={
            <Link href="/graph" className="label transition-colors hover:text-accent">
              expand →
            </Link>
          }
        >
          <AttackGraph snapshot={graph} height={430} />
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-line/60 px-4 py-2.5">
            {["Credential Access", "Privilege Escalation", "Lateral Movement", "Data Exfiltration", "Cryptojacking", "Denial of Service", "Persistence / Backdoor"].map(
              (c) => (
                <span key={c} className="flex items-center gap-1.5 text-[11.5px] text-dim">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ background: classColor(c) }}
                  />
                  {c}
                </span>
              ),
            )}
          </div>
        </Panel>

        <div className="flex flex-col gap-4">
          <Panel title="Environment posture" hint="live DAEG severity and spread">
            <div className="flex items-center gap-5">
              <Gauge
                value={sev}
                color={severityColor(sev)}
                label={sev.toFixed(2)}
                caption="severity"
              />
              <div className="flex-1 space-y-2.5">
                <Metric
                  label="compromised assets"
                  value={status ? commas(status.tracked_assets) : "—"}
                />
                <Metric
                  label="attack edges"
                  value={status ? commas(status.attack_edges) : "—"}
                />
                <Metric
                  label="analysis backend"
                  value={(status?.backend ?? "—").toUpperCase()}
                  color="var(--violet)"
                />
                {quota && (
                  <div
                    className="num -mt-1 text-right text-[11.5px] text-mute"
                    title="free-tier budget; incidents fall back to the deterministic reasoner once it is spent"
                  >
                    {quota.model} · {quota.used_this_minute ?? 0}/
                    {quota.requests_per_minute ?? 0} per min · {quota.used_today ?? 0}/
                    {quota.requests_per_day ?? 0} today
                    {!!quota.cooling_down_s && (
                      <span className="text-amber"> · cooling {quota.cooling_down_s}s</span>
                    )}
                  </div>
                )}
                <div>
                  <div className="label mb-1.5">severity trend</div>
                  <Sparkline
                    data={history.map((h) => h.severity)}
                    color={severityColor(sev)}
                    height={38}
                  />
                </div>
              </div>
            </div>
          </Panel>

          <Panel title="Threat mix" hint="classified attack events since reset">
            {classParts.length ? (
              <>
                <StackedBar parts={classParts} height={12} />
                <ul className="mt-3 space-y-1.5">
                  {classParts.slice(0, 7).map((p) => (
                    <li key={p.label} className="flex items-center gap-2 text-[13px]">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-sm"
                        style={{ background: p.color }}
                      />
                      <span className="flex-1 truncate text-dim">{p.label}</span>
                      <span className="num text-[12.5px]" style={{ color: p.color }}>
                        {commas(p.value)}
                      </span>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <Empty>no attack classes observed yet</Empty>
            )}
          </Panel>
        </div>
      </div>

      {/* --- feed ------------------------------------------------------- */}
      <Panel
        className="mt-4"
        title="Incident stream"
        hint="newest first · click any row for the full explainable report"
        bodyClass="p-0"
        right={
          <Link href="/incidents" className="label transition-colors hover:text-accent">
            all incidents →
          </Link>
        }
      >
        <IncidentFeed incidents={incidents} limit={12} />
      </Panel>
    </>
  );
}

function Metric({
  label,
  value,
  color = "var(--text)",
}: {
  label: string;
  value: string;
  color?: string;
}) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="label">{label}</span>
      <span className="num text-[15px] font-semibold" style={{ color }}>
        {value}
      </span>
    </div>
  );
}
