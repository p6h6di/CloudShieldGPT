"use client";

import { useEffect, useRef, useState } from "react";
import { WS_BASE, getGraph, getIncidents, getStatus } from "./api";
import type { GraphSnapshot, IncidentSummary, Status, StreamFrame } from "./types";

export type Connection = "connecting" | "live" | "polling" | "offline";

export interface Live {
  status: Status | null;
  incidents: IncidentSummary[];
  graph: GraphSnapshot | null;
  connection: Connection;
  /** Rolling p95-latency / severity history, one point per frame. */
  history: { t: number; severity: number; latency: number; events: number }[];
}

const MAX_INCIDENTS = 250;  // matches the service's own ring buffer
const MAX_HISTORY = 90;

/**
 * Subscribes to /ws/stream. The socket only carries deltas, so the hook seeds
 * itself from the REST endpoints first and falls back to polling them if the
 * socket cannot be established (e.g. a proxy that strips upgrades).
 */
export function useLive(): Live {
  const [status, setStatus] = useState<Status | null>(null);
  const [incidents, setIncidents] = useState<IncidentSummary[]>([]);
  const [graph, setGraph] = useState<GraphSnapshot | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [history, setHistory] = useState<Live["history"]>([]);
  const seen = useRef<Set<string>>(new Set());

  const pushStatus = (s: Status) => {
    setStatus(s);
    setHistory((h) =>
      [
        ...h,
        {
          t: Date.now(),
          severity: s.severity,
          latency: s.latency_ms.p95,
          events: s.events_processed,
        },
      ].slice(-MAX_HISTORY),
    );
  };

  const mergeIncidents = (fresh: IncidentSummary[]) => {
    if (!fresh.length) return;
    setIncidents((prev) => {
      const add = fresh.filter((i) => !seen.current.has(i.incident_id));
      add.forEach((i) => seen.current.add(i.incident_id));
      if (!add.length) return prev;
      return [...add.reverse(), ...prev].slice(0, MAX_INCIDENTS);
    });
  };

  // Seed from REST so a freshly-mounted page is never empty.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [s, inc, g] = await Promise.all([
          getStatus(),
          getIncidents(250),
          getGraph(55),
        ]);
        if (cancelled) return;
        pushStatus(s);
        inc.forEach((i) => seen.current.add(i.incident_id));
        setIncidents(inc);
        setGraph(g);
      } catch {
        if (!cancelled) setConnection("offline");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Live socket, with a polling fallback.
  useEffect(() => {
    let ws: WebSocket | null = null;
    let poll: ReturnType<typeof setInterval> | null = null;
    let retry: ReturnType<typeof setTimeout> | null = null;
    let closed = false;

    const startPolling = () => {
      if (poll || closed) return;
      setConnection((c) => (c === "offline" ? c : "polling"));
      poll = setInterval(async () => {
        try {
          const [s, inc, g] = await Promise.all([
            getStatus(),
            getIncidents(20),
            getGraph(55),
          ]);
          pushStatus(s);
          mergeIncidents(inc.slice().reverse());
          setGraph(g);
          setConnection("polling");
        } catch {
          setConnection("offline");
        }
      }, 2000);
    };

    const stopPolling = () => {
      if (poll) clearInterval(poll);
      poll = null;
    };

    const connect = () => {
      try {
        ws = new WebSocket(`${WS_BASE}/ws/stream`);
      } catch {
        startPolling();
        return;
      }
      ws.onopen = () => {
        if (closed) return;
        stopPolling();
        setConnection("live");
      };
      ws.onmessage = (ev) => {
        if (closed) return;
        const frame = JSON.parse(ev.data as string) as StreamFrame;
        if (frame.status) pushStatus(frame.status);
        if (frame.incidents?.length) mergeIncidents(frame.incidents);
        if (frame.graph) setGraph(frame.graph);
      };
      // React's development double-mount tears the first socket down while it
      // is still connecting; without this guard that socket's error handler
      // would start a poller the torn-down effect can no longer clear.
      ws.onerror = () => {
        if (closed) return;
        startPolling();
      };
      ws.onclose = () => {
        if (closed) return;
        startPolling();
        retry = setTimeout(connect, 4000);
      };
    };

    connect();
    return () => {
      closed = true;
      stopPolling();
      if (retry) clearTimeout(retry);
      ws?.close();
    };
  }, []);

  return { status, incidents, graph, connection, history };
}
