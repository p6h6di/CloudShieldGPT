import type { ReactNode } from "react";

/** Bordered surface with an optional titled header. */
export function Panel({
  title,
  hint,
  right,
  className = "",
  bodyClass = "p-4",
  children,
}: {
  title?: ReactNode;
  hint?: ReactNode;
  right?: ReactNode;
  className?: string;
  bodyClass?: string;
  children: ReactNode;
}) {
  return (
    <section className={`panel flex min-w-0 flex-col ${className}`}>
      {(title || right) && (
        <header className="panel-head">
          <div className="min-w-0">
            <h2 className="truncate text-[14px] font-semibold tracking-tight">{title}</h2>
            {hint && <p className="label mt-0.5 truncate">{hint}</p>}
          </div>
          {right}
        </header>
      )}
      <div className={`min-w-0 flex-1 ${bodyClass}`}>{children}</div>
    </section>
  );
}

export function PageTitle({
  title,
  subtitle,
  right,
}: {
  title: string;
  subtitle?: string;
  right?: ReactNode;
}) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-[24px] font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="mt-1 max-w-3xl text-[14px] text-dim">{subtitle}</p>}
      </div>
      {right}
    </div>
  );
}

/** Big-number KPI tile with an optional inline visual. */
export function StatTile({
  label,
  value,
  unit,
  sub,
  accent = "var(--accent)",
  visual,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  sub?: ReactNode;
  accent?: string;
  visual?: ReactNode;
}) {
  return (
    <div className="panel relative overflow-hidden p-4">
      <div
        className="absolute inset-x-0 top-0 h-px"
        style={{ background: `linear-gradient(90deg, transparent, ${accent}, transparent)` }}
      />
      <div className="label">{label}</div>
      <div className="mt-1.5 flex items-end gap-1.5">
        <span className="num text-[28px] leading-none font-semibold" style={{ color: accent }}>
          {value}
        </span>
        {unit && <span className="num pb-0.5 text-[13px] text-mute">{unit}</span>}
      </div>
      {sub && <div className="mt-2 text-[12.5px] text-dim">{sub}</div>}
      {visual && <div className="mt-3">{visual}</div>}
    </div>
  );
}

export function Badge({
  children,
  color = "var(--text-dim)",
  solid = false,
  title,
}: {
  children: ReactNode;
  color?: string;
  solid?: boolean;
  title?: string;
}) {
  return (
    <span
      title={title}
      className="num inline-flex items-center rounded-md px-1.5 py-0.5 text-[11px] font-semibold tracking-wider uppercase"
      style={
        solid
          ? { background: color, color: "#04070d" }
          : { color, background: `color-mix(in srgb, ${color} 14%, transparent)`,
              border: `1px solid color-mix(in srgb, ${color} 34%, transparent)` }
      }
    >
      {children}
    </span>
  );
}

/** Horizontal labelled bar, used for evidence / class distributions. */
export function BarRow({
  label,
  value,
  display,
  color = "var(--accent)",
  max = 1,
  sub,
}: {
  label: ReactNode;
  value: number;
  display?: string;
  color?: string;
  max?: number;
  sub?: ReactNode;
}) {
  const w = Math.max(0.6, Math.min(100, (value / max) * 100));
  return (
    <div className="group">
      <div className="flex items-baseline justify-between gap-3">
        <span className="truncate text-[13px] text-dim">{label}</span>
        <span className="num shrink-0 text-[13px] font-medium" style={{ color }}>
          {display ?? value.toFixed(3)}
        </span>
      </div>
      <div className="mt-1 h-[6px] overflow-hidden rounded-full bg-[#131d33]">
        <div
          className="h-full rounded-full transition-[width] duration-500"
          style={{ width: `${w}%`, background: color, boxShadow: `0 0 10px -2px ${color}` }}
        />
      </div>
      {sub && <div className="mt-1 text-[11.5px] text-mute">{sub}</div>}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="flex h-full min-h-[120px] items-center justify-center px-6 text-center text-[13.5px] text-mute">
      {children}
    </div>
  );
}

export function KeyValue({ k, v }: { k: string; v: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/60 py-1.5 last:border-0">
      <span className="label">{k}</span>
      <span className="num text-[13.5px]">{v}</span>
    </div>
  );
}
