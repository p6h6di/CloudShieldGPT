"use client";

import { useId } from "react";

/** Filled sparkline for a rolling series. */
export function Sparkline({
  data,
  color = "var(--accent)",
  height = 44,
  min,
  max,
}: {
  data: number[];
  color?: string;
  height?: number;
  min?: number;
  max?: number;
}) {
  const id = useId();
  if (data.length < 2)
    return <div style={{ height }} className="rounded-md bg-[#0e1729]" />;

  const lo = min ?? Math.min(...data);
  const hi = max ?? Math.max(...data);
  const span = hi - lo || 1;
  const w = 100;
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * w;
    const y = height - ((v - lo) / span) * (height - 6) - 3;
    return [x, y] as const;
  });
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
  const area = `${line} L${w},${height} L0,${height} Z`;
  const [lx, ly] = pts[pts.length - 1];

  return (
    <svg viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none" style={{ height, width: "100%" }}>
      <defs>
        <linearGradient id={`g${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.35" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#g${id})`} />
      <path d={line} fill="none" stroke={color} strokeWidth="1.4" vectorEffect="non-scaling-stroke" />
      <circle cx={lx} cy={ly} r="1.8" fill={color} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/** Radial gauge for a 0..1 score. */
export function Gauge({
  value,
  color = "var(--accent)",
  size = 132,
  label,
  caption,
}: {
  value: number;
  color?: string;
  size?: number;
  label?: string;
  caption?: string;
}) {
  const r = size / 2 - 12;
  const c = 2 * Math.PI * r;
  const sweep = 0.75; // three-quarter dial
  const v = Math.max(0, Math.min(1, value));
  return (
    <div className="relative flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-[225deg]">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke="#16223c"
          strokeWidth="9"
          strokeLinecap="round"
          strokeDasharray={`${c * sweep} ${c}`}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="9"
          strokeLinecap="round"
          strokeDasharray={`${c * sweep * v} ${c}`}
          style={{ transition: "stroke-dasharray 700ms ease, stroke 700ms ease", filter: `drop-shadow(0 0 6px ${color}66)` }}
        />
      </svg>
      <div className="absolute flex flex-col items-center">
        <span className="num text-[28px] leading-none font-semibold" style={{ color }}>
          {label ?? v.toFixed(2)}
        </span>
        {caption && <span className="label mt-1">{caption}</span>}
      </div>
    </div>
  );
}

/** Grouped horizontal bars for model comparisons. */
export function GroupedBars({
  categories,
  series,
  formatter = (v: number) => v.toFixed(3),
  max,
}: {
  categories: string[];
  series: { name: string; color: string; values: number[] }[];
  formatter?: (v: number) => string;
  max?: number;
}) {
  const hi = max ?? Math.max(...series.flatMap((s) => s.values)) * 1.06;
  return (
    <div className="space-y-3.5">
      {categories.map((cat, i) => (
        <div key={cat}>
          <div className="label mb-1.5">{cat}</div>
          <div className="space-y-1.5">
            {series.map((s) => (
              <div key={s.name} className="flex items-center gap-2.5">
                <span className="w-28 shrink-0 truncate text-[12.5px] text-dim">{s.name}</span>
                <div className="h-[9px] flex-1 overflow-hidden rounded-sm bg-[#131d33]">
                  <div
                    className="h-full rounded-sm transition-[width] duration-700"
                    style={{
                      width: `${Math.max(1, (s.values[i] / hi) * 100)}%`,
                      background: s.color,
                      boxShadow: `0 0 12px -3px ${s.color}`,
                    }}
                  />
                </div>
                <span className="num w-16 shrink-0 text-right text-[12.5px]" style={{ color: s.color }}>
                  {formatter(s.values[i])}
                </span>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

/** Confusion-matrix heatmap, row-normalised. */
export function Heatmap({
  matrix,
  labels,
  colour = "34, 211, 238",
}: {
  matrix: number[][];
  labels: string[];
  colour?: string;
}) {
  const short = labels.map((l) =>
    l
      .split(/[\s/_]+/)
      .map((w) => w[0])
      .join("")
      .slice(0, 3)
      .toUpperCase(),
  );
  return (
    <div className="overflow-x-auto">
      <table className="num border-separate border-spacing-[3px] text-[11.5px]">
        <thead>
          <tr>
            <th className="label px-1 text-right">true ↓ / pred →</th>
            {short.map((s, i) => (
              <th key={i} className="label px-1 pb-1 text-center" title={labels[i]}>
                {s}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={i}>
                <th className="label pr-2 text-right font-normal whitespace-nowrap" title={labels[i]}>
                  {short[i]}
                </th>
                {row.map((v, j) => {
                  const frac = v / total;
                  const on = frac > 0.0004;
                  return (
                    <td
                      key={j}
                      title={`${labels[i]} → ${labels[j]}: ${v} (${(frac * 100).toFixed(2)}%)`}
                      className="h-9 w-11 rounded-[4px] text-center align-middle"
                      style={{
                        background: on
                          ? `rgba(${i === j ? colour : "251, 113, 133"}, ${Math.max(0.09, Math.pow(frac, 0.42))})`
                          : "#0d1526",
                        color: frac > 0.45 ? "#04070d" : on ? "var(--text)" : "var(--text-mute)",
                        outline: i === j ? "1px solid #22d3ee55" : "none",
                      }}
                    >
                      {on ? (frac >= 0.01 ? `${(frac * 100).toFixed(0)}%` : "·") : ""}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Multi-series line chart with axes, for training curves / scaling. */
export function LineChart({
  series,
  xLabels,
  yFormat = (v: number) => v.toFixed(2),
  height = 190,
  yMin,
  yMax,
}: {
  series: { name: string; color: string; values: number[] }[];
  xLabels: (string | number)[];
  yFormat?: (v: number) => string;
  height?: number;
  yMin?: number;
  yMax?: number;
}) {
  const all = series.flatMap((s) => s.values);
  const lo = yMin ?? Math.min(...all);
  const hi = yMax ?? Math.max(...all);
  const span = hi - lo || 1;
  const W = 320;
  const H = height;
  const padL = 34;
  const padB = 20;
  const px = (i: number, n: number) => padL + (i / Math.max(1, n - 1)) * (W - padL - 6);
  const py = (v: number) => H - padB - ((v - lo) / span) * (H - padB - 10);

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height }}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <g key={f}>
            <line
              x1={padL}
              x2={W - 6}
              y1={py(lo + f * span)}
              y2={py(lo + f * span)}
              stroke="#1a2540"
              strokeWidth="0.6"
            />
            <text x={padL - 5} y={py(lo + f * span) + 3} textAnchor="end" fontSize="8" fill="#5f6f8c">
              {yFormat(lo + f * span)}
            </text>
          </g>
        ))}
        {series.map((s) => (
          <path
            key={s.name}
            d={s.values
              .map((v, i) => `${i ? "L" : "M"}${px(i, s.values.length)},${py(v)}`)
              .join(" ")}
            fill="none"
            stroke={s.color}
            strokeWidth="1.6"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
        ))}
        {series.map((s) =>
          s.values.map((v, i) => (
            <circle key={`${s.name}${i}`} cx={px(i, s.values.length)} cy={py(v)} r="2" fill={s.color} />
          )),
        )}
        {xLabels.map((l, i) => (
          <text
            key={i}
            x={px(i, xLabels.length)}
            y={H - 6}
            textAnchor="middle"
            fontSize="8"
            fill="#5f6f8c"
          >
            {l}
          </text>
        ))}
      </svg>
      <div className="mt-1 flex flex-wrap gap-3">
        {series.map((s) => (
          <span key={s.name} className="flex items-center gap-1.5 text-[12px] text-dim">
            <span className="h-[2px] w-4 rounded-full" style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Stacked proportional bar — one segment per category. */
export function StackedBar({
  parts,
  height = 10,
}: {
  parts: { label: string; value: number; color: string }[];
  height?: number;
}) {
  const total = parts.reduce((a, p) => a + p.value, 0) || 1;
  return (
    <div className="flex overflow-hidden rounded-full bg-[#131d33]" style={{ height }}>
      {parts.map((p) => (
        <div
          key={p.label}
          title={`${p.label}: ${p.value}`}
          className="h-full transition-[width] duration-700"
          style={{ width: `${(p.value / total) * 100}%`, background: p.color }}
        />
      ))}
    </div>
  );
}
