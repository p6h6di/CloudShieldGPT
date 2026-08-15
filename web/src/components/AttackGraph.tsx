"use client";

import { useEffect, useRef, useState } from "react";
import type { GraphNode, GraphSnapshot } from "@/lib/types";
import { TIER_COLORS, TIER_NAMES, assetGlyph, classColor } from "@/lib/format";

interface Body {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  node: GraphNode;
  born: number;
}

/**
 * DAEG viewer. Assets are laid out on concentric rings by tier — identity on
 * the outside, data at the core — and a light force relaxation spreads them
 * within their ring, so an attack that walks inward is visible as motion
 * toward the centre rather than as an arbitrary blob.
 */
export function AttackGraph({
  snapshot,
  height = 460,
  fill = false,
  onSelect,
  selected,
}: {
  snapshot: GraphSnapshot | null;
  height?: number;
  /** Grow to the height of the parent instead of using `height` as a fixed box. */
  fill?: boolean;
  onSelect?: (n: GraphNode | null) => void;
  selected?: number | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const bodies = useRef<Map<number, Body>>(new Map());
  const seats = useRef<Map<number, number>>(new Map());
  const snapRef = useRef<GraphSnapshot | null>(snapshot);
  const hoverRef = useRef<number | null>(null);
  const selRef = useRef<number | null>(selected ?? null);
  const [hover, setHover] = useState<{ node: GraphNode; x: number; y: number } | null>(null);
  const [boxWidth, setBoxWidth] = useState(0);

  // The animation loop reads the latest props off refs rather than restarting
  // on every frame the socket delivers.
  useEffect(() => {
    snapRef.current = snapshot;
  }, [snapshot]);
  useEffect(() => {
    selRef.current = selected ?? null;
  }, [selected]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const wrap = wrapRef.current!;
    const ctx = canvas.getContext("2d")!;
    let raf = 0;
    let w = 0;
    let h = 0;

    const resize = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      w = wrap.clientWidth;
      h = wrap.clientHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      setBoxWidth(w);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);

    const ringRadius = (tier: number) => {
      const base = Math.min(w, h) * 0.42;
      return base * (0.34 + 0.22 * (3 - Math.max(0, Math.min(3, tier))));
    };

    const sync = () => {
      const snap = snapRef.current;
      if (!snap) return;
      const live = new Set(snap.nodes.map((n) => n.id));
      for (const id of bodies.current.keys())
        if (!live.has(id)) bodies.current.delete(id);
      snap.nodes.forEach((n) => {
        const b = bodies.current.get(n.id);
        if (b) {
          b.node = n;
          return;
        }
        // Golden-angle seeding spreads arrivals around the ring instead of
        // dropping them all on one arc for the repulsion to untangle.
        const seat = seats.current.get(n.tier) ?? 0;
        seats.current.set(n.tier, seat + 1);
        const a = seat * 2.399963 + n.tier * 0.7;
        const r = ringRadius(n.tier);
        bodies.current.set(n.id, {
          id: n.id,
          x: w / 2 + Math.cos(a) * r,
          y: h / 2 + Math.sin(a) * r,
          vx: 0,
          vy: 0,
          node: n,
          born: performance.now(),
        });
      });
    };

    const step = () => {
      const snap = snapRef.current;
      sync();
      const list = [...bodies.current.values()];
      const cx = w / 2;
      const cy = h / 2;

      // ring constraint
      for (const b of list) {
        const target = ringRadius(b.node.tier);
        const dx = b.x - cx;
        const dy = b.y - cy;
        const d = Math.hypot(dx, dy) || 1;
        const f = (target - d) * 0.09;
        b.vx += (dx / d) * f;
        b.vy += (dy / d) * f;
      }
      // pairwise repulsion
      for (let i = 0; i < list.length; i++) {
        for (let j = i + 1; j < list.length; j++) {
          const a = list[i];
          const c = list[j];
          const dx = c.x - a.x;
          const dy = c.y - a.y;
          const d2 = dx * dx + dy * dy;
          if (d2 > 90000 || d2 < 0.01) continue;
          const d = Math.sqrt(d2);
          const f = 520 / d2;
          a.vx -= (dx / d) * f;
          a.vy -= (dy / d) * f;
          c.vx += (dx / d) * f;
          c.vy += (dy / d) * f;
        }
      }
      // attack edges act as springs
      for (const e of snap?.edges ?? []) {
        const a = bodies.current.get(e.source);
        const c = bodies.current.get(e.target);
        if (!a || !c) continue;
        const dx = c.x - a.x;
        const dy = c.y - a.y;
        const d = Math.hypot(dx, dy) || 1;
        const f = (d - 130) * 0.0012;
        a.vx += (dx / d) * f;
        a.vy += (dy / d) * f;
        c.vx -= (dx / d) * f;
        c.vy -= (dy / d) * f;
      }
      for (const b of list) {
        b.vx *= 0.86;
        b.vy *= 0.86;
        b.x += Math.max(-6, Math.min(6, b.vx));
        b.y += Math.max(-6, Math.min(6, b.vy));
        b.x = Math.max(18, Math.min(w - 18, b.x));
        b.y = Math.max(18, Math.min(h - 18, b.y));
      }
    };

    const draw = () => {
      const snap = snapRef.current;
      const now = performance.now();
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2;
      const cy = h / 2;

      // tier rings
      for (let t = 3; t >= 0; t--) {
        ctx.beginPath();
        ctx.arc(cx, cy, ringRadius(t), 0, Math.PI * 2);
        ctx.strokeStyle = "#1b2b49";
        ctx.setLineDash([2, 6]);
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#33435f";
        ctx.font = "10px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(TIER_NAMES[3 - t] ?? "", cx, cy - ringRadius(t) - 7);
        ctx.textAlign = "start";
      }

      // edges
      for (const e of snap?.edges ?? []) {
        const a = bodies.current.get(e.source);
        const b = bodies.current.get(e.target);
        if (!a || !b) continue;
        const alpha = 0.22 + Math.min(0.6, e.weight * 0.55);
        const mx = (a.x + b.x) / 2 + (b.y - a.y) * 0.14;
        const my = (a.y + b.y) / 2 - (b.x - a.x) * 0.14;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.quadraticCurveTo(mx, my, b.x, b.y);
        ctx.strokeStyle = `rgba(251, 113, 133, ${alpha})`;
        ctx.lineWidth = 1 + Math.min(2.4, e.weight * 1.8);
        ctx.stroke();

        // travelling pulse along the edge
        const t = ((now / 1400) % 1 + (e.source % 7) / 7) % 1;
        const qx = (1 - t) * (1 - t) * a.x + 2 * (1 - t) * t * mx + t * t * b.x;
        const qy = (1 - t) * (1 - t) * a.y + 2 * (1 - t) * t * my + t * t * b.y;
        ctx.beginPath();
        ctx.arc(qx, qy, 2.1, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 190, 200, 0.85)";
        ctx.fill();

        // arrow head
        const ang = Math.atan2(b.y - my, b.x - mx);
        const r = radiusOf(b.node) + 3;
        const hx = b.x - Math.cos(ang) * r;
        const hy = b.y - Math.sin(ang) * r;
        ctx.beginPath();
        ctx.moveTo(hx, hy);
        ctx.lineTo(hx - Math.cos(ang - 0.4) * 7, hy - Math.sin(ang - 0.4) * 7);
        ctx.lineTo(hx - Math.cos(ang + 0.4) * 7, hy - Math.sin(ang + 0.4) * 7);
        ctx.closePath();
        ctx.fillStyle = `rgba(251, 113, 133, ${alpha + 0.2})`;
        ctx.fill();
      }

      // nodes
      for (const b of bodies.current.values()) {
        const n = b.node;
        const r = radiusOf(n);
        const col = classColor(n.tactic);
        const isHover = hoverRef.current === n.id;
        const isSel = selRef.current === n.id;
        const age = Math.min(1, (now - b.born) / 600);

        // compromise halo
        ctx.beginPath();
        ctx.arc(b.x, b.y, r + 5 + n.compromise * 7, 0, Math.PI * 2);
        const grd = ctx.createRadialGradient(b.x, b.y, r, b.x, b.y, r + 6 + n.compromise * 8);
        grd.addColorStop(0, hexA(col, 0.32 * n.compromise * age));
        grd.addColorStop(1, hexA(col, 0));
        ctx.fillStyle = grd;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(b.x, b.y, r * age, 0, Math.PI * 2);
        ctx.fillStyle = hexA(col, 0.2 + 0.45 * n.compromise);
        ctx.fill();
        ctx.lineWidth = isSel ? 2.4 : isHover ? 1.8 : 1.2;
        ctx.strokeStyle = isSel || isHover ? "#e8f2ff" : hexA(col, 0.9);
        ctx.stroke();

        // criticality tick on the rim
        if (n.criticality > 0.75) {
          ctx.beginPath();
          ctx.arc(b.x, b.y, r + 3.4, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * n.criticality);
          ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }

        ctx.fillStyle = "#e6edf7";
        ctx.font = `${Math.max(10, r * 0.95)}px var(--font-geist-mono), monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(assetGlyph(n.type), b.x, b.y + 0.5);
        ctx.textAlign = "start";
        ctx.textBaseline = "alphabetic";
      }
      ctx.font = "10px var(--font-geist-mono), monospace";
    };

    const frame = () => {
      step();
      draw();
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);

    const pick = (ev: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let found: Body | null = null;
      for (const b of bodies.current.values()) {
        if (Math.hypot(b.x - mx, b.y - my) <= radiusOf(b.node) + 4) found = b;
      }
      return { found, mx, my };
    };

    const onMove = (ev: MouseEvent) => {
      const { found, mx, my } = pick(ev);
      hoverRef.current = found?.id ?? null;
      canvas.style.cursor = found ? "pointer" : "default";
      setHover(found ? { node: found.node, x: mx, y: my } : null);
    };
    const onLeave = () => {
      hoverRef.current = null;
      setHover(null);
    };
    const onClick = (ev: MouseEvent) => {
      const { found } = pick(ev);
      onSelect?.(found?.node ?? null);
    };

    canvas.addEventListener("mousemove", onMove);
    canvas.addEventListener("mouseleave", onLeave);
    canvas.addEventListener("click", onClick);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("mousemove", onMove);
      canvas.removeEventListener("mouseleave", onLeave);
      canvas.removeEventListener("click", onClick);
    };
  }, [onSelect]);

  return (
    <div
      ref={wrapRef}
      className={`relative w-full ${fill ? "flex-1" : ""}`}
      style={fill ? { minHeight: height } : { height }}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />
      {hover && (
        <div
          className="pointer-events-none absolute z-10 w-52 rounded-lg border border-line bg-[#0a111fee] p-2.5 shadow-xl backdrop-blur"
          style={{
            left: Math.min(hover.x + 14, Math.max(6, (boxWidth || 400) - 220)),
            top: Math.max(6, hover.y - 92),
          }}
        >
          <div className="num flex items-center justify-between text-[13px] font-semibold">
            <span>
              {hover.node.type}#{hover.node.id}
            </span>
            <span style={{ color: TIER_COLORS[hover.node.tier] }}>
              {TIER_NAMES[hover.node.tier]}
            </span>
          </div>
          <div className="mt-1 text-[12px]" style={{ color: classColor(hover.node.tactic) }}>
            {hover.node.tactic}
          </div>
          <dl className="num mt-1.5 space-y-0.5 text-[11.5px] text-dim">
            <Row k="compromise" v={hover.node.compromise.toFixed(3)} />
            <Row k="criticality" v={hover.node.criticality.toFixed(2)} />
            <Row k="exposure" v={hover.node.exposure.toFixed(2)} />
            <Row k="events" v={String(hover.node.events)} />
          </dl>
        </div>
      )}
      {!snapshot?.nodes.length && (
        <div className="absolute inset-0 flex items-center justify-center text-[13.5px] text-mute">
          waiting for the first compromised asset…
        </div>
      )}
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex justify-between">
      <dt>{k}</dt>
      <dd className="text-text">{v}</dd>
    </div>
  );
}

const radiusOf = (n: GraphNode) => 7 + n.criticality * 8 + n.compromise * 3;

/** CSS hex / named colour → rgba string at the given alpha. */
function hexA(hex: string, a: number) {
  const m = /^#?([\da-f]{6})$/i.exec(hex.trim());
  if (!m) return `rgba(124, 141, 181, ${a})`;
  const v = parseInt(m[1], 16);
  return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${a})`;
}
