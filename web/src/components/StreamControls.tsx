"use client";

import { useState } from "react";
import { control } from "@/lib/api";
import type { Status } from "@/lib/types";

const SPEEDS = [0.5, 1, 2, 5, 10];

/** Start / pause / speed / reset for the replay worker. */
export function StreamControls({ status }: { status: Status | null }) {
  const [busy, setBusy] = useState<string | null>(null);
  const run = async (cmd: "start" | "pause" | "reset" | "speed", value?: number) => {
    setBusy(cmd);
    try {
      await control(cmd, value);
    } catch {
      /* the live hook will surface the connection state */
    } finally {
      setBusy(null);
    }
  };
  const running = status?.running ?? false;

  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        onClick={() => run(running ? "pause" : "start")}
        disabled={busy !== null}
        className="num rounded-lg border border-line bg-[#0f1929] px-3 py-1.5 text-[12.5px] font-semibold tracking-wide uppercase transition-colors hover:border-accent/60 hover:text-accent disabled:opacity-50"
      >
        {running ? "❚❚ pause" : "▶ resume"}
      </button>

      <div className="flex items-center overflow-hidden rounded-lg border border-line">
        {SPEEDS.map((s) => (
          <button
            key={s}
            onClick={() => run("speed", s)}
            className="num border-r border-line px-2.5 py-1.5 text-[12.5px] transition-colors last:border-0"
            style={
              status?.speed === s
                ? { background: "#16233d", color: "var(--accent)" }
                : { color: "var(--text-mute)" }
            }
          >
            {s}×
          </button>
        ))}
      </div>

      <button
        onClick={() => run("reset")}
        disabled={busy !== null}
        className="num rounded-lg border border-line px-3 py-1.5 text-[12.5px] tracking-wide text-mute uppercase transition-colors hover:border-rose/60 hover:text-rose disabled:opacity-50"
      >
        ↺ reset
      </button>
    </div>
  );
}
