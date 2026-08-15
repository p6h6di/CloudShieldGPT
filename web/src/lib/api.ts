import type {
  ChatEvent,
  ChatInfo,
  GraphSnapshot,
  IncidentReport,
  IncidentSummary,
  Metrics,
  Status,
} from "./types";

/** Base URL of the CloudShieldGPT++ FastAPI service. */
export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") || "http://127.0.0.1:8088";

export const WS_BASE = API_BASE.replace(/^http/, "ws");

async function get<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store", ...init });
  if (!res.ok) throw new Error(`${path} → ${res.status}`);
  return (await res.json()) as T;
}

export const getStatus = () => get<Status>("/api/status");

export const getIncidents = (limit = 40) =>
  get<IncidentSummary[]>(`/api/incidents?limit=${limit}`);

export const getIncident = (id: string) =>
  get<IncidentReport>(`/api/incident/${id}`);

export const getGraph = (maxNodes = 60) =>
  get<GraphSnapshot>(`/api/graph?max_nodes=${maxNodes}`);

export const getMetrics = () => get<Metrics>("/api/metrics");

export const reportMarkdownUrl = (id: string) =>
  `${API_BASE}/api/report/${id}.md`;

export const getChatInfo = () => get<ChatInfo>("/api/chat/info");

/**
 * Stream one assistant turn, invoking `onEvent` per SSE frame.
 *
 * The service answers with `text/event-stream`; frames arrive as
 * `data: {json}\n\n`, so the reader buffers until a blank line rather than
 * assuming one chunk is one event.
 */
export async function streamChat(
  message: string,
  sessionId: string | null,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = `${res.status}`;
    try {
      detail = ((await res.json()) as { error?: string }).error ?? detail;
    } catch {
      /* the body was not JSON; the status is all we have */
    }
    onEvent({ type: "error", message: detail });
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut = buffer.indexOf("\n\n");
    while (cut !== -1) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const payload = frame
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trim())
        .join("");
      if (payload) {
        try {
          onEvent(JSON.parse(payload) as ChatEvent);
        } catch {
          /* ignore a partial or malformed frame rather than killing the turn */
        }
      }
      cut = buffer.indexOf("\n\n");
    }
  }
}

export async function resetChat(sessionId: string): Promise<void> {
  await fetch(`${API_BASE}/api/chat/reset?session_id=${encodeURIComponent(sessionId)}`, {
    method: "POST",
  });
}

export async function control(
  command: "start" | "pause" | "reset" | "speed",
  value?: number,
): Promise<Status> {
  const q = value === undefined ? "" : `?value=${value}`;
  const res = await fetch(`${API_BASE}/api/control/${command}${q}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(`control/${command} → ${res.status}`);
  return (await res.json()) as Status;
}
