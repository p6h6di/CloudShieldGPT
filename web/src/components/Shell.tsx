"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useLiveContext } from "./LiveProvider";
import { commas, duration } from "@/lib/format";

const NAV = [
  { href: "/console", label: "Operations", hint: "live console", glyph: "◎" },
  { href: "/graph", label: "Attack Graph", hint: "DAEG", glyph: "⬡" },
  { href: "/incidents", label: "Incidents", hint: "reports", glyph: "▤" },
  { href: "/assistant", label: "Assistant", hint: "grounded chat", glyph: "⌁" },
  { href: "/benchmarks", label: "Benchmarks", hint: "evaluation", glyph: "▥" },
  { href: "/architecture", label: "Architecture", hint: "system", glyph: "◈" },
];

const CONN_STYLE = {
  live: { color: "var(--accent-2)", text: "LIVE" },
  polling: { color: "var(--amber)", text: "POLLING" },
  connecting: { color: "var(--text-dim)", text: "CONNECTING" },
  offline: { color: "var(--rose)", text: "OFFLINE" },
} as const;

export function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const { status, connection } = useLiveContext();
  const conn = CONN_STYLE[connection];
  // status.incidents is the depth of a 250-deep ring buffer, not a running
  // total; the per-class counters are the only cumulative source.
  const raised = Object.values(status?.class_counts ?? {}).reduce((a, b) => a + b, 0);

  return (
    <div className="flex min-h-screen">
      {/* --- rail ---------------------------------------------------- */}
      <aside className="sticky top-0 hidden h-screen w-[252px] shrink-0 flex-col border-r border-line bg-[#070b14]/80 backdrop-blur md:flex">
        <Link href="/" className="flex items-center gap-3 px-5 py-5" title="back to overview">
          <Logo />
          <div className="leading-tight">
            <div className="text-[16px] font-semibold tracking-tight">
              CloudShield
              <span className="text-accent">GPT++</span>
            </div>
            <div className="label whitespace-nowrap">autonomous cloud SOC</div>
          </div>
        </Link>

        <nav className="mt-2 flex flex-col gap-1 px-3">
          {NAV.map((n) => {
            const active = path === n.href || path.startsWith(`${n.href}/`);
            return (
              <Link
                key={n.href}
                href={n.href}
                className={`group relative flex items-center gap-3 rounded-lg px-3 py-2.5 transition-colors ${
                  active
                    ? "bg-[#12203a] text-text"
                    : "text-dim hover:bg-[#0e1626] hover:text-text"
                }`}
              >
                <span
                  className={`num text-[14px] ${active ? "text-accent" : "text-mute group-hover:text-dim"}`}
                >
                  {n.glyph}
                </span>
                <span className="flex-1">
                  <span className="block text-[14.5px] font-medium">{n.label}</span>
                  <span className="label block">{n.hint}</span>
                </span>
                {active && (
                  <span className="absolute inset-y-2 left-0 w-[2px] rounded-full bg-accent" />
                )}
              </Link>
            );
          })}
        </nav>

        <div className="mt-auto space-y-3 px-5 py-5">
          <div className="panel px-3 py-3">
            <div className="label mb-2">replay stream</div>
            <Meter
              value={
                status && status.stream_total
                  ? status.stream_position / status.stream_total
                  : 0
              }
            />
            <div className="num mt-2 flex justify-between text-[11.5px] text-mute">
              <span>{status ? commas(status.stream_position) : "—"}</span>
              <span>{status ? commas(status.stream_total) : "—"} events</span>
            </div>
          </div>
          <div className="num flex items-center justify-between text-[11.5px] text-mute">
            <span>uptime {status ? duration(status.uptime_s) : "—"}</span>
            <span className="uppercase">{status?.backend ?? "—"} agents</span>
          </div>
        </div>
      </aside>

      {/* --- main ---------------------------------------------------- */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center gap-4 border-b border-line bg-[#070b14]/75 px-5 py-3 backdrop-blur">
          <div className="md:hidden">
            <Logo />
          </div>
          <nav className="flex gap-1 overflow-x-auto md:hidden">
            {NAV.map((n) => (
              <Link
                key={n.href}
                href={n.href}
                className="whitespace-nowrap rounded-md px-2.5 py-1.5 text-[13px] text-dim hover:text-text"
              >
                {n.label}
              </Link>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-5">
            <HeaderStat
              label="events"
              value={status ? commas(status.events_processed) : "—"}
            />
            <HeaderStat
              label="incidents"
              value={status ? commas(raised) : "—"}
            />
            <HeaderStat
              label="auto actions"
              value={status ? commas(status.autonomous_actions) : "—"}
              accent="var(--rose)"
            />
            <div
              className="flex items-center gap-2 rounded-full border border-line bg-[#0b1220] px-3 py-1.5"
              title={`stream ${connection}`}
            >
              <span
                className="live-dot inline-block h-[7px] w-[7px] rounded-full"
                style={{ background: conn.color, color: conn.color }}
              />
              <span className="label" style={{ color: conn.color }}>
                {conn.text}
              </span>
            </div>
          </div>
        </header>

        <main className="min-w-0 flex-1 p-5">{children}</main>
      </div>
    </div>
  );
}

function HeaderStat({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: string;
}) {
  return (
    <div className="hidden text-right sm:block">
      <div className="label">{label}</div>
      <div className="num text-[16px] font-semibold" style={{ color: accent }}>
        {value}
      </div>
    </div>
  );
}

function Meter({ value }: { value: number }) {
  return (
    <div className="h-1.5 overflow-hidden rounded-full bg-[#16203a]">
      <div
        className="h-full rounded-full bg-gradient-to-r from-accent to-violet transition-[width] duration-700"
        style={{ width: `${Math.max(1, Math.min(100, value * 100))}%` }}
      />
    </div>
  );
}

function Logo() {
  return (
    <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden>
      <defs>
        <linearGradient id="shield" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#22d3ee" />
          <stop offset="100%" stopColor="#a78bfa" />
        </linearGradient>
      </defs>
      <path
        d="M16 2.5 4.5 7v9.2C4.5 23 9.4 28.3 16 30.5c6.6-2.2 11.5-7.5 11.5-14.3V7z"
        fill="url(#shield)"
        fillOpacity="0.14"
        stroke="url(#shield)"
        strokeWidth="1.4"
      />
      <circle cx="16" cy="13" r="2.6" fill="#22d3ee" />
      <circle cx="10" cy="20.5" r="1.9" fill="#a78bfa" />
      <circle cx="22" cy="20.5" r="1.9" fill="#34d399" />
      <path
        d="M16 13 10 20.5M16 13l6 7.5M10 20.5h12"
        stroke="#7dd3fc"
        strokeOpacity="0.55"
        strokeWidth="1.1"
      />
    </svg>
  );
}
