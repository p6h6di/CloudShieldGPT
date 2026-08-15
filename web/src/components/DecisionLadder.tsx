"use client";

import { DECISIONS, decisionColor } from "@/lib/format";

const CAPTION: Record<string, string> = {
  MONITOR: "log only",
  ANALYST_REVIEW: "queued for a human",
  ANALYST_ESCALATION: "paged, priority queue",
  AUTONOMOUS_RESPONSE: "acted without a human",
};

/** The four-rung escalation ladder, with the reached rung lit. */
export function DecisionLadder({ decision }: { decision: string }) {
  const reached = DECISIONS.indexOf(decision as (typeof DECISIONS)[number]);
  return (
    <ol className="space-y-1.5">
      {DECISIONS.map((d, i) => {
        const active = i === reached;
        const passed = reached >= 0 && i < reached;
        const color = decisionColor(d);
        return (
          <li
            key={d}
            className="flex items-center gap-3 rounded-lg border px-3 py-2 transition-colors"
            style={{
              borderColor: active ? `color-mix(in srgb, ${color} 55%, transparent)` : "var(--line)",
              background: active ? `color-mix(in srgb, ${color} 11%, transparent)` : "transparent",
              opacity: passed ? 0.75 : active ? 1 : 0.42,
            }}
          >
            <span
              className="num grid h-6 w-6 shrink-0 place-items-center rounded-md text-[11px] font-semibold"
              style={{
                background: active ? color : "#141f36",
                color: active ? "#04070d" : "var(--text-mute)",
              }}
            >
              {i + 1}
            </span>
            <span className="min-w-0 flex-1">
              <span
                className="block text-[13px] font-medium"
                style={{ color: active ? color : "var(--text-dim)" }}
              >
                {d.replace(/_/g, " ").toLowerCase()}
              </span>
              <span className="label">{CAPTION[d]}</span>
            </span>
            {active && (
              <span className="label" style={{ color }}>
                reached
              </span>
            )}
          </li>
        );
      })}
    </ol>
  );
}
