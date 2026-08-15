"use client";

import { useMemo, useState } from "react";
import { IncidentFeed } from "@/components/IncidentFeed";
import { useLiveContext } from "@/components/LiveProvider";
import { StackedBar } from "@/components/charts";
import { Panel, PageTitle, StatTile } from "@/components/ui";
import { classColor, commas, decisionColor, pct } from "@/lib/format";
import { DECISIONS } from "@/lib/format";

type Sort = "recent" | "severity" | "blast";

export default function IncidentsPage() {
  const { incidents } = useLiveContext();
  const [query, setQuery] = useState("");
  const [decision, setDecision] = useState<string>("all");
  const [onlyStealth, setOnlyStealth] = useState(false);
  const [sort, setSort] = useState<Sort>("recent");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const rows = incidents.filter((i) => {
      if (decision !== "all" && i.decision !== decision) return false;
      if (onlyStealth && !i.stealth) return false;
      if (!q) return true;
      return (
        i.incident_id.toLowerCase().includes(q) ||
        i.threat_class.toLowerCase().includes(q) ||
        i.asset.toLowerCase().includes(q) ||
        (i.action ?? "").toLowerCase().includes(q) ||
        i.top_evidence.some((e) => e.toLowerCase().includes(q))
      );
    });
    const cmp = {
      recent: (a: typeof rows[0], b: typeof rows[0]) => b.time - a.time,
      severity: (a: typeof rows[0], b: typeof rows[0]) => b.severity - a.severity,
      blast: (a: typeof rows[0], b: typeof rows[0]) => b.blast_radius - a.blast_radius,
    }[sort];
    return [...rows].sort(cmp);
  }, [incidents, query, decision, onlyStealth, sort]);

  const byDecision = useMemo(() => {
    const acc: Record<string, number> = {};
    incidents.forEach((i) => (acc[i.decision] = (acc[i.decision] ?? 0) + 1));
    return acc;
  }, [incidents]);

  const byClass = useMemo(() => {
    const acc: Record<string, number> = {};
    incidents.forEach((i) => (acc[i.threat_class] = (acc[i.threat_class] ?? 0) + 1));
    return Object.entries(acc)
      .sort((a, b) => b[1] - a[1])
      .map(([label, value]) => ({ label, value, color: classColor(label) }));
  }, [incidents]);

  const auto = incidents.filter((i) => i.autonomous).length;
  const stealth = incidents.filter((i) => i.stealth).length;
  const meanSeverity =
    incidents.reduce((a, i) => a + i.severity, 0) / Math.max(1, incidents.length);

  return (
    <>
      <PageTitle
        title="Incidents"
        subtitle="Every escalated event in this session, with the decision the ladder reached. Open one for the full explainable report: evidence, agent reasoning, predicted next move and the executed control."
      />

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="in buffer" value={commas(incidents.length)} />
        <StatTile
          label="autonomously contained"
          value={commas(auto)}
          accent="var(--rose)"
          sub={`${pct(auto / Math.max(1, incidents.length), 0)} of buffered incidents`}
        />
        <StatTile
          label="stealth records"
          value={commas(stealth)}
          accent="var(--violet)"
          sub="attenuated per-record signature"
        />
        <StatTile
          label="mean severity"
          value={meanSeverity.toFixed(2)}
          accent="var(--amber)"
          visual={<StackedBar parts={byClass} height={8} />}
        />
      </div>

      <Panel
        className="mt-4"
        bodyClass="p-0"
        title={`${filtered.length} matching incident${filtered.length === 1 ? "" : "s"}`}
        hint="live buffer — the service keeps the most recent 250"
        right={
          <div className="flex flex-wrap items-center gap-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="search id, class, asset, evidence…"
              className="num w-56 rounded-lg border border-line bg-[#0b1220] px-2.5 py-1.5 text-[12.5px] outline-none placeholder:text-mute focus:border-accent/60"
            />
            <select
              value={decision}
              onChange={(e) => setDecision(e.target.value)}
              className="num rounded-lg border border-line bg-[#0b1220] px-2 py-1.5 text-[12.5px] outline-none focus:border-accent/60"
            >
              <option value="all">all decisions</option>
              {DECISIONS.map((d) => (
                <option key={d} value={d}>
                  {d.toLowerCase().replace(/_/g, " ")} ({byDecision[d] ?? 0})
                </option>
              ))}
            </select>
            <select
              value={sort}
              onChange={(e) => setSort(e.target.value as Sort)}
              className="num rounded-lg border border-line bg-[#0b1220] px-2 py-1.5 text-[12.5px] outline-none focus:border-accent/60"
            >
              <option value="recent">newest</option>
              <option value="severity">severity</option>
              <option value="blast">blast radius</option>
            </select>
            <button
              onClick={() => setOnlyStealth((v) => !v)}
              className="num rounded-lg border px-2.5 py-1.5 text-[12.5px] transition-colors"
              style={
                onlyStealth
                  ? { borderColor: "var(--violet)", color: "var(--violet)" }
                  : { borderColor: "var(--line)", color: "var(--text-mute)" }
              }
            >
              stealth only
            </button>
          </div>
        }
      >
        <div className="flex flex-wrap gap-x-5 gap-y-2 border-b border-line/60 px-4 py-2.5">
          {DECISIONS.map((d) => (
            <span key={d} className="flex items-center gap-2 text-[12px]">
              <span
                className="h-2 w-2 rounded-full"
                style={{ background: decisionColor(d) }}
              />
              <span className="text-dim">{d.toLowerCase().replace(/_/g, " ")}</span>
              <span className="num text-mute">{byDecision[d] ?? 0}</span>
            </span>
          ))}
        </div>
        <IncidentFeed incidents={filtered} limit={120} />
      </Panel>
    </>
  );
}
