"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getChatInfo, resetChat, streamChat } from "@/lib/api";
import type { ChatInfo, ChatMessage, ChatToolCall, Quota } from "@/lib/types";
import { Badge, Empty, Panel } from "./ui";
import { Markdown } from "./Markdown";

/** What each tool reads, so the grounding surface is legible without a doc. */
const TOOL_HINT: Record<string, string> = {
  get_system_status: "live counters, severity, latency, backend",
  list_incidents: "the incident buffer, filterable",
  get_incident: "one full explainable report",
  get_attack_graph: "DAEG severity, edges, riskiest assets",
  get_asset: "asset posture and compromise state",
  search_techniques: "the ATT&CK-style knowledge base",
  get_evaluation: "measured results from artifacts/",
  explain_feature: "the 42-feature telemetry schema",
};

export function Chat() {
  const [info, setInfo] = useState<ChatInfo | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [quota, setQuota] = useState<Quota | null>(null);
  const sessionRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const threadRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    let alive = true;
    getChatInfo()
      .then((i) => {
        if (!alive) return;
        setInfo(i);
        setQuota(i.quota);
      })
      .catch(() =>
        alive &&
        setInfo({
          available: false,
          reason: "the pipeline service is not reachable — start it with scripts/run_ui.sh",
          model: null,
          quota: {},
          suggestions: [],
          tools: [],
          sessions: 0,
        }),
      );
    return () => {
      alive = false;
      abortRef.current?.abort();
    };
  }, []);

  // Keep the newest turn in view while tokens stream in.
  useEffect(() => {
    const el = threadRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const send = useCallback(
    async (text: string) => {
      const message = text.trim();
      if (!message || busy) return;
      setDraft("");
      setBusy(true);
      setMessages((m) => [
        ...m,
        { role: "user", text: message },
        { role: "assistant", text: "", tools: [], pending: true },
      ]);

      const patch = (fn: (m: ChatMessage) => ChatMessage) =>
        setMessages((all) => all.map((m, i) => (i === all.length - 1 ? fn(m) : m)));

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      try {
        await streamChat(
          message,
          sessionRef.current,
          (ev) => {
            switch (ev.type) {
              case "start":
                sessionRef.current = ev.session_id;
                break;
              case "tool":
                patch((m) => ({
                  ...m,
                  tools: [
                    ...(m.tools ?? []),
                    { name: ev.name, args: ev.args, summary: ev.summary, ms: ev.ms },
                  ],
                }));
                break;
              case "delta":
                patch((m) => ({ ...m, text: m.text + ev.text }));
                break;
              case "done":
                sessionRef.current = ev.session_id;
                setQuota(ev.quota);
                patch((m) => ({
                  ...m,
                  // the final reply is authoritative: streamed deltas can be
                  // interleaved with tool turns
                  text: ev.reply || m.text,
                  tools: ev.tools_used.length ? ev.tools_used : m.tools,
                  pending: false,
                }));
                break;
              case "error":
                patch((m) => ({ ...m, text: ev.message, error: true, pending: false }));
                break;
            }
          },
          ctrl.signal,
        );
      } catch (err) {
        if (!ctrl.signal.aborted) {
          patch((m) => ({
            ...m,
            text: err instanceof Error ? err.message : "the request failed",
            error: true,
            pending: false,
          }));
        }
      } finally {
        patch((m) => (m.pending ? { ...m, pending: false } : m));
        abortRef.current = null;
        setBusy(false);
        inputRef.current?.focus();
      }
    },
    [busy],
  );

  const clear = useCallback(async () => {
    abortRef.current?.abort();
    const sid = sessionRef.current;
    sessionRef.current = null;
    setMessages([]);
    setBusy(false);
    if (sid) await resetChat(sid).catch(() => {});
  }, []);

  const available = info?.available ?? false;

  return (
    <div className="grid min-h-0 gap-4 xl:grid-cols-[minmax(0,1fr)_310px]">
      <Panel
        className="min-h-[70vh]"
        bodyClass="flex min-h-0 flex-1 flex-col p-0"
        title="Security assistant"
        hint="grounded in live pipeline state — every claim comes from a tool read"
        right={
          <div className="flex items-center gap-2">
            {info && (
              <Badge color={available ? "var(--accent2)" : "var(--rose)"}>
                {available ? (info.model ?? "gemini") : "unavailable"}
              </Badge>
            )}
            {messages.length > 0 && (
              <button
                onClick={clear}
                className="label rounded-md border border-line px-2 py-1 hover:border-accent hover:text-accent"
              >
                new chat
              </button>
            )}
          </div>
        }
      >
        <div ref={threadRef} className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
          {messages.length === 0 ? (
            <Opening info={info} onPick={send} />
          ) : (
            messages.map((m, i) => <Bubble key={i} message={m} />)
          )}
        </div>

        <Composer
          ref={inputRef}
          draft={draft}
          setDraft={setDraft}
          onSend={send}
          busy={busy}
          disabled={!available}
          placeholder={
            available
              ? "Ask about the running system — incidents, assets, decisions, metrics"
              : "The assistant is unavailable"
          }
        />
      </Panel>

      <div className="space-y-4">
        <Panel title="Grounding" hint={`${info?.tools.length ?? 0} read-only tools`}>
          {info?.tools.length ? (
            <ul className="space-y-2">
              {info.tools.map((t) => (
                <li key={t}>
                  <div className="num text-[12.5px] text-accent">{t}</div>
                  <div className="text-[12px] text-mute">{TOOL_HINT[t] ?? "live state"}</div>
                </li>
              ))}
            </ul>
          ) : (
            <Empty>tool surface unavailable</Empty>
          )}
        </Panel>

        {quota && quota.requests_per_minute !== undefined && (
          <Panel title="Free-tier budget" hint="separate from the agent layer's">
            <QuotaBar
              label="this minute"
              used={quota.used_this_minute ?? 0}
              limit={quota.requests_per_minute ?? 0}
            />
            <div className="mt-3">
              <QuotaBar
                label="today"
                used={quota.used_today ?? 0}
                limit={quota.requests_per_day ?? 0}
              />
            </div>
            {!!quota.cooling_down_s && (
              <p className="mt-3 text-[12px] text-amber">
                rate-limited by Google — retrying in {Math.ceil(quota.cooling_down_s)}s
              </p>
            )}
          </Panel>
        )}

        <Panel title="What it will not do">
          <ul className="space-y-2 text-[12.5px] text-dim">
            <li className="flex gap-2">
              <span className="text-mute">›</span>
              <span>Act. It is read-only: no mitigations, thresholds or replay control.</span>
            </li>
            <li className="flex gap-2">
              <span className="text-mute">›</span>
              <span>Invent IDs or numbers. If a tool returns nothing, it says so.</span>
            </li>
            <li className="flex gap-2">
              <span className="text-mute">›</span>
              <span>
                Claim the corpus is real. It is synthesised to the paper&apos;s stated shape.
              </span>
            </li>
          </ul>
        </Panel>
      </div>
    </div>
  );
}

function Opening({
  info,
  onPick,
}: {
  info: ChatInfo | null;
  onPick: (s: string) => void;
}) {
  if (!info) {
    return <Empty>connecting to the assistant…</Empty>;
  }
  if (!info.available) {
    return (
      <div className="mx-auto max-w-lg py-10 text-center">
        <div className="num text-[28px] text-mute">⌁</div>
        <h3 className="mt-3 text-[15px] font-semibold">The assistant is not running</h3>
        <p className="mt-2 text-[13.5px] text-dim">{info.reason}</p>
        <pre className="num mt-4 overflow-x-auto rounded-lg border border-line bg-[#070d18] p-3 text-left text-[12.5px] text-dim">
          {"export GEMINI_API_KEY=...\nbash scripts/run_ui.sh"}
        </pre>
        <p className="mt-3 text-[12.5px] text-mute">
          Everything else in the console works without a key — only the assistant and the
          LLM-backed agents need one.
        </p>
      </div>
    );
  }
  return (
    <div className="py-6">
      <div className="mx-auto max-w-xl text-center">
        <h3 className="text-[16px] font-semibold">Ask about the running system</h3>
        <p className="mt-2 text-[13.5px] text-dim">
          The assistant reads live status, the incident buffer, explainable reports, the attack
          graph, the technique knowledge base and the measured evaluation — then answers from
          what it read.
        </p>
      </div>
      <div className="mx-auto mt-5 grid max-w-2xl gap-2 sm:grid-cols-2">
        {info.suggestions.map((s) => (
          <button
            key={s}
            onClick={() => onPick(s)}
            className="rounded-xl border border-line bg-[#0a111f] p-3 text-left text-[13.5px] text-dim transition-colors hover:border-accent/50 hover:text-text"
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  );
}

function Bubble({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-accent/25 bg-[#0d2231] px-3.5 py-2.5 text-[14px] whitespace-pre-wrap">
          {message.text}
        </div>
      </div>
    );
  }
  return (
    <div className="flex gap-3">
      <span
        className="num mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-lg text-[14px]"
        style={{
          color: message.error ? "var(--rose)" : "var(--accent)",
          background: message.error ? "#fb718519" : "#22d3ee14",
        }}
      >
        {message.error ? "!" : "◎"}
      </span>
      <div className="min-w-0 flex-1">
        {!!message.tools?.length && <ToolStrip calls={message.tools} />}
        {message.error ? (
          <p className="text-[13.5px] text-rose">{message.text}</p>
        ) : message.text ? (
          <Markdown text={message.text} />
        ) : null}
        {message.pending && (
          <span className="live-dot mt-1 inline-block h-2 w-2 rounded-full bg-accent text-accent" />
        )}
      </div>
    </div>
  );
}

function ToolStrip({ calls }: { calls: ChatToolCall[] }) {
  return (
    <div className="mb-2 flex flex-wrap gap-1.5">
      {calls.map((c, i) => (
        <span
          key={i}
          title={`${c.name}(${JSON.stringify(c.args)}) → ${c.summary} · ${c.ms} ms`}
          className="num inline-flex items-center gap-1.5 rounded-md border border-line bg-[#0a111f] px-2 py-1 text-[11.5px] text-mute"
        >
          <span className="text-violet">⌁</span>
          <span className="text-dim">{c.name}</span>
          <span className="max-w-[190px] truncate">{c.summary}</span>
        </span>
      ))}
    </div>
  );
}

function QuotaBar({ label, used, limit }: { label: string; used: number; limit: number }) {
  const frac = limit ? Math.min(1, used / limit) : 0;
  const color = frac > 0.85 ? "var(--rose)" : frac > 0.6 ? "var(--amber)" : "var(--accent2)";
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="label">{label}</span>
        <span className="num text-[12.5px]" style={{ color }}>
          {used}/{limit}
        </span>
      </div>
      <div className="mt-1.5 h-[6px] overflow-hidden rounded-full bg-[#131d33]">
        <div
          className="h-full rounded-full transition-[width] duration-500"
          style={{ width: `${Math.max(2, frac * 100)}%`, background: color }}
        />
      </div>
    </div>
  );
}

function Composer({
  ref,
  draft,
  setDraft,
  onSend,
  busy,
  disabled,
  placeholder,
}: {
  ref: React.RefObject<HTMLTextAreaElement | null>;
  draft: string;
  setDraft: (s: string) => void;
  onSend: (s: string) => void;
  busy: boolean;
  disabled: boolean;
  placeholder: string;
}) {
  return (
    <div className="border-t border-line/60 p-3">
      <div className="flex items-end gap-2 rounded-xl border border-line bg-[#080e1a] p-2 focus-within:border-accent/45">
        <textarea
          ref={ref}
          rows={1}
          value={draft}
          disabled={disabled}
          placeholder={placeholder}
          onChange={(e) => {
            setDraft(e.target.value);
            e.target.style.height = "auto";
            e.target.style.height = `${Math.min(160, e.target.scrollHeight)}px`;
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              onSend(draft);
              e.currentTarget.style.height = "auto";
            }
          }}
          className="max-h-40 min-h-[34px] flex-1 resize-none bg-transparent px-2 py-1.5 text-[14px] outline-none placeholder:text-mute disabled:cursor-not-allowed"
        />
        <button
          onClick={() => onSend(draft)}
          disabled={disabled || busy || !draft.trim()}
          className="rounded-lg bg-accent px-3 py-2 text-[13px] font-semibold text-[#04070d] transition-opacity disabled:opacity-30"
        >
          {busy ? "…" : "Ask"}
        </button>
      </div>
      <p className="label mt-2 px-1">
        enter to send · shift+enter for a newline · answers cite incident and technique IDs
      </p>
    </div>
  );
}
