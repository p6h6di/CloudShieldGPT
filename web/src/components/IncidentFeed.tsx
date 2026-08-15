"use client";

import Link from "next/link";
import type { IncidentSummary } from "@/lib/types";
import { assetGlyph, bandColor, classColor, decisionColor, ms, pct } from "@/lib/format";
import { Badge, Empty } from "./ui";

export function IncidentFeed({
  incidents,
  limit = 14,
  dense = false,
}: {
  incidents: IncidentSummary[];
  limit?: number;
  dense?: boolean;
}) {
  if (!incidents.length)
    return <Empty>no incidents yet — benign traffic only so far</Empty>;

  return (
    <ul className="divide-y divide-line/60">
      {incidents.slice(0, limit).map((i, idx) => (
        <li key={i.incident_id} className={idx === 0 ? "slide-in" : undefined}>
          <Link
            href={`/incidents/${i.incident_id}`}
            className="group flex items-center gap-3 px-3 py-2.5 transition-colors hover:bg-[#101a2e]"
          >
            <span
              className="h-9 w-[3px] shrink-0 rounded-full"
              style={{
                background: bandColor(i.severity_band),
                boxShadow: `0 0 10px -1px ${bandColor(i.severity_band)}`,
              }}
            />
            <span
              className="num grid h-8 w-8 shrink-0 place-items-center rounded-md text-[15px]"
              style={{
                color: classColor(i.threat_class),
                background: `color-mix(in srgb, ${classColor(i.threat_class)} 12%, transparent)`,
              }}
              title={i.asset_type}
            >
              {assetGlyph(i.asset_type)}
            </span>

            <span className="min-w-0 flex-1">
              <span className="flex items-center gap-2">
                <span
                  className="truncate text-[14px] font-medium"
                  style={{ color: classColor(i.threat_class) }}
                >
                  {i.threat_class}
                </span>
                {i.stealth && (
                  <Badge color="var(--violet)" title="attenuated per-record signature">
                    stealth
                  </Badge>
                )}
                {i.autonomous && (
                  <Badge color="var(--rose)" title={`autonomous action: ${i.action}`}>
                    auto · {i.action}
                  </Badge>
                )}
              </span>
              <span className="num mt-0.5 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11.5px] text-mute">
                <span className="text-dim">{i.asset}</span>
                <span>crit {i.criticality.toFixed(2)}</span>
                <span>blast {i.blast_radius}</span>
                {i.path_length > 1 && <span>chain {i.path_length}</span>}
                {!dense && i.next_target && (
                  <span title="highest-probability next target">
                    → {i.next_target.asset_type}#{i.next_target.node_id} (
                    {pct(i.next_target.probability, 0)})
                  </span>
                )}
              </span>
            </span>

            <span className="hidden shrink-0 text-right sm:block">
              <span className="label" style={{ color: decisionColor(i.decision) }}>
                {i.decision.replace(/_/g, " ")}
              </span>
              <span className="num mt-0.5 block text-[12px] text-mute">
                conf {pct(i.fused_confidence ?? i.confidence, 0)} · {ms(i.latency_ms)}
              </span>
            </span>

            <span
              className="num w-11 shrink-0 text-right text-[14px] font-semibold"
              style={{ color: bandColor(i.severity_band) }}
            >
              {i.severity.toFixed(2)}
            </span>
          </Link>
        </li>
      ))}
    </ul>
  );
}
