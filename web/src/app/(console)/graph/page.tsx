"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { AttackGraph } from "@/components/AttackGraph";
import { Gauge } from "@/components/charts";
import { useLiveContext } from "@/components/LiveProvider";
import { StreamControls } from "@/components/StreamControls";
import { Badge, Empty, KeyValue, Panel, PageTitle } from "@/components/ui";
import type { GraphNode } from "@/lib/types";
import {
  TIER_COLORS,
  TIER_NAMES,
  assetGlyph,
  classColor,
  commas,
  severityColor,
} from "@/lib/format";

export default function GraphPage() {
  const { graph, status, incidents } = useLiveContext();
  const [selected, setSelected] = useState<GraphNode | null>(null);

  const node = useMemo(() => {
    if (!selected || !graph) return selected;
    return graph.nodes.find((n) => n.id === selected.id) ?? selected;
  }, [selected, graph]);

  const tierCounts = useMemo(() => {
    const c = [0, 0, 0, 0];
    graph?.nodes.forEach((n) => (c[n.tier] = (c[n.tier] ?? 0) + 1));
    return c;
  }, [graph]);

  // Rank by compromise weighted by what the asset is worth, and show that same
  // composite — ranking on one number while displaying another reads as a bug.
  const hottest = useMemo(
    () =>
      (graph?.nodes ?? [])
        .map((n) => ({ n, risk: n.compromise * (0.35 + 0.65 * n.criticality) }))
        .sort((a, b) => b.risk - a.risk)
        .slice(0, 8),
    [graph],
  );

  const nodeIncidents = useMemo(
    () => (node ? incidents.filter((i) => i.node_id === node.id).slice(0, 5) : []),
    [incidents, node],
  );

  const sev = graph?.severity ?? 0;

  return (
    <>
      <PageTitle
        title="Dynamic Attack Evolution Graph"
        subtitle="Per-asset compromise state with time decay, and attack edges between adjacent assets whose events fall inside the same window. Rings are asset tiers; the data tier sits at the core."
        right={<StreamControls status={status} />}
      />

      <div className="grid gap-4 xl:grid-cols-[1fr_340px]">
        <Panel
          bodyClass="flex flex-col p-0"
          title="Live topology"
          hint="click an asset to inspect it"
        >
          <AttackGraph
            snapshot={graph}
            height={560}
            fill
            onSelect={setSelected}
            selected={node?.id ?? null}
          />
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line/60 px-4 py-2.5">
            <div className="flex flex-wrap gap-x-4 gap-y-1.5">
              {TIER_NAMES.map((t, i) => (
                <span key={t} className="flex items-center gap-1.5 text-[11.5px] text-dim">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ background: TIER_COLORS[i] }}
                  />
                  {t} · {tierCounts[i] ?? 0}
                </span>
              ))}
            </div>
            <span className="label">
              node size = criticality · halo = compromise · gold rim = crown jewel
            </span>
          </div>
        </Panel>

        <div className="flex flex-col gap-4">
          <Panel title="Blast state">
            <div className="flex items-center gap-4">
              <Gauge
                value={sev}
                color={severityColor(sev)}
                size={116}
                label={sev.toFixed(2)}
                caption="severity"
              />
              <div className="flex-1 space-y-1">
                <KeyValue k="tracked assets" v={commas(graph?.compromised_assets ?? 0)} />
                <KeyValue k="rendered" v={commas(graph?.nodes.length ?? 0)} />
                <KeyValue k="attack edges" v={commas(graph?.edges.length ?? 0)} />
              </div>
            </div>
          </Panel>

          <Panel
            title={node ? `${node.type}#${node.id}` : "Asset inspector"}
            hint={node ? node.tactic : "select a node in the graph"}
          >
            {node ? (
              <div className="space-y-3">
                <div className="flex items-center gap-3">
                  <span
                    className="num grid h-11 w-11 place-items-center rounded-lg text-[22px]"
                    style={{
                      color: classColor(node.tactic),
                      background: `color-mix(in srgb, ${classColor(node.tactic)} 12%, transparent)`,
                    }}
                  >
                    {assetGlyph(node.type)}
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge color={TIER_COLORS[node.tier]}>{TIER_NAMES[node.tier]} tier</Badge>
                    <Badge color={classColor(node.tactic)}>{node.tactic}</Badge>
                    {node.criticality >= 0.9 && (
                      <Badge color="var(--amber)">crown jewel</Badge>
                    )}
                  </div>
                </div>
                <div className="space-y-1">
                  <KeyValue k="compromise" v={node.compromise.toFixed(3)} />
                  <KeyValue k="criticality" v={node.criticality.toFixed(3)} />
                  <KeyValue k="exposure" v={node.exposure.toFixed(3)} />
                  <KeyValue k="events observed" v={commas(node.events)} />
                  <KeyValue k="last seen" v={`t+${node.last_seen.toFixed(0)}s`} />
                </div>
                {nodeIncidents.length > 0 && (
                  <div>
                    <div className="label mb-1.5">recent incidents on this asset</div>
                    <ul className="space-y-1">
                      {nodeIncidents.map((i) => (
                        <li key={i.incident_id}>
                          <Link
                            href={`/incidents/${i.incident_id}`}
                            className="num flex items-center justify-between rounded-md border border-line/70 px-2 py-1.5 text-[12.5px] transition-colors hover:border-accent/50"
                          >
                            <span className="text-dim">{i.incident_id}</span>
                            <span style={{ color: classColor(i.threat_class) }}>
                              {i.threat_class}
                            </span>
                          </Link>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <Empty>no asset selected</Empty>
            )}
          </Panel>

          <Panel
            title="Most dangerous assets"
            hint="risk = compromise weighted by criticality"
          >
            {hottest.length ? (
              <ul className="space-y-1.5">
                {hottest.map(({ n, risk }) => (
                  <li key={n.id}>
                    <button
                      onClick={() => setSelected(n)}
                      className="flex w-full items-center gap-2.5 rounded-md px-1.5 py-1.5 text-left transition-colors hover:bg-[#101a2e]"
                      title={`compromise ${n.compromise.toFixed(2)} · criticality ${n.criticality.toFixed(2)}`}
                    >
                      <span
                        className="num text-[14px]"
                        style={{ color: classColor(n.tactic) }}
                      >
                        {assetGlyph(n.type)}
                      </span>
                      <span className="num min-w-0 flex-1 truncate text-[12.5px] text-dim">
                        {n.type}#{n.id}
                      </span>
                      <span className="h-1.5 w-16 overflow-hidden rounded-full bg-[#131d33]">
                        <span
                          className="block h-full rounded-full"
                          style={{
                            width: `${Math.max(3, risk * 100)}%`,
                            background: classColor(n.tactic),
                          }}
                        />
                      </span>
                      <span className="num w-9 text-right text-[12px] text-mute">
                        {risk.toFixed(2)}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <Empty>graph is clean</Empty>
            )}
          </Panel>
        </div>
      </div>
    </>
  );
}
