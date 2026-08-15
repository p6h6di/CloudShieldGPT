"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { AttackGraph } from "@/components/AttackGraph";
import { useLiveContext } from "@/components/LiveProvider";
import { getMetrics } from "@/lib/api";
import type { Metrics } from "@/lib/types";
import { commas, compact, pct } from "@/lib/format";

/**
 * Numbers recorded in RESULTS.md by the last full evaluation run. They are
 * shown when the service is not reachable, and replaced by whatever the
 * running service reports as soon as it is.
 */
const RECORDED = {
  accuracy: 0.9919735561213837,
  macroF1: 0.9884174814124389,
  fpr: 0.0038073020973172825,
  latencyP95s: 0.217,
  records: 2_450_000,
  nodes: 185_000,
  edges: 1_250_000,
  clear: 0.995233458629591,
  stealth: 0.9175976751695188,
  baselineStealth: 0.8929932192444301,
  mrr: 0.4184176100148225,
  oracleMrr: 0.41932090341662387,
  rlReward: 1.2859275335567173,
  isolateReward: -0.2468459337100385,
};

export default function LandingPage() {
  const { status, graph, connection } = useLiveContext();
  const [metrics, setMetrics] = useState<Metrics | null>(null);

  useEffect(() => {
    getMetrics()
      .then(setMetrics)
      .catch(() => {});
  }, []);

  const test = metrics?.detection?.cloudshield?.test_calibrated;
  const bilstm = metrics?.detection?.bilstm?.test_calibrated;
  const evalr = metrics?.evaluation;
  const pred = metrics?.prediction;
  const policy = metrics?.response?.policy_comparison;

  const m = {
    accuracy: test?.accuracy ?? RECORDED.accuracy,
    macroF1: test?.macro_f1 ?? RECORDED.macroF1,
    fpr: test?.fpr ?? RECORDED.fpr,
    latencyP95s: evalr?.end_to_end.incident_latency_s.p95 ?? RECORDED.latencyP95s,
    records: evalr?.dataset.records ?? RECORDED.records,
    nodes: evalr?.dataset.graph.nodes ?? RECORDED.nodes,
    edges: evalr?.dataset.graph.edges ?? RECORDED.edges,
    clear: test?.clear.accuracy ?? RECORDED.clear,
    stealth: test?.stealth.accuracy ?? RECORDED.stealth,
    baselineStealth: bilstm?.stealth.accuracy ?? RECORDED.baselineStealth,
    mrr: pred?.test_gnn.mrr ?? RECORDED.mrr,
    oracleMrr: pred?.oracle_ceiling.mrr ?? RECORDED.oracleMrr,
    rlReward:
      (policy?.rl_policy as { mean_reward: number } | undefined)?.mean_reward ??
      RECORDED.rlReward,
    isolateReward:
      (policy?.always_isolate as { mean_reward: number } | undefined)?.mean_reward ??
      RECORDED.isolateReward,
  };

  const online = connection === "live" || connection === "polling";

  return (
    <div className="min-h-screen">
      <LandingNav online={online} />

      {/* --- hero -------------------------------------------------------- */}
      <header className="relative mx-auto max-w-[1400px] px-6 pt-10 pb-6 lg:pt-16">
        <div className="grid items-center gap-10 lg:grid-cols-[1fr_1fr]">
          <div>
            <span className="label inline-flex items-center gap-2 rounded-full border border-line bg-[#0b1220] px-3 py-1.5">
              <span className="h-1.5 w-1.5 rounded-full bg-accent" />
              autonomous cloud security · capstone system
            </span>

            <h1 className="mt-5 text-[44px] leading-[1.08] font-semibold tracking-tight lg:text-[58px]">
              Cloud attacks, detected,
              <br />
              <span className="bg-gradient-to-r from-accent via-blue to-violet bg-clip-text text-transparent">
                predicted and contained
              </span>
              <br />
              before an analyst reads them.
            </h1>

            <p className="mt-5 max-w-xl text-[16px] leading-relaxed text-dim">
              CloudShieldGPT++ classifies cloud telemetry, folds it into a{" "}
              <span className="text-text">dynamic attack evolution graph</span>, ranks where the
              attacker moves next, argues the case through{" "}
              <span className="text-text">four collaborating agents</span>, and lets a
              reinforcement-learning policy act on its own once confidence and severity both
              clear their bars.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                href="/console"
                className="group relative inline-flex items-center gap-2 overflow-hidden rounded-xl bg-gradient-to-r from-accent to-blue px-5 py-3 text-[15px] font-semibold text-[#03070f] transition-transform hover:scale-[1.02]"
              >
                Open the live console
                <span className="transition-transform group-hover:translate-x-0.5">→</span>
              </Link>
              <Link
                href="/benchmarks"
                className="inline-flex items-center gap-2 rounded-xl border border-line px-5 py-3 text-[15px] text-dim transition-colors hover:border-accent/60 hover:text-accent"
              >
                See the evaluation
              </Link>
            </div>

            <p className="num mt-5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[12.5px] text-mute">
              {online && status ? (
                <>
                  <span className="flex items-center gap-1.5 text-accent2">
                    <span className="live-dot h-1.5 w-1.5 rounded-full bg-accent2" />
                    replaying held-out telemetry right now
                  </span>
                  <span>{commas(status.events_processed)} events</span>
                  <span>{commas(status.incidents)} incidents buffered</span>
                  <span>{commas(status.autonomous_actions)} autonomous actions</span>
                </>
              ) : (
                <span>
                  service offline — start it with{" "}
                  <code className="rounded bg-[#101a2c] px-1.5 py-0.5 text-accent">
                    bash scripts/run_ui.sh
                  </code>
                </span>
              )}
            </p>
          </div>

          <div className="panel relative flex min-h-[420px] flex-col overflow-hidden">
            <div className="panel-head">
              <div>
                <h2 className="text-[14px] font-semibold">
                  {graph?.nodes.length ? "Live attack graph" : "Attack graph"}
                </h2>
                <p className="label mt-0.5">
                  {graph?.nodes.length
                    ? "compromised assets on tier rings · data tier at the core"
                    : "starts drawing as soon as the service is up"}
                </p>
              </div>
              {graph?.nodes.length ? (
                <Link href="/graph" className="label hover:text-accent">
                  expand →
                </Link>
              ) : null}
            </div>
            {graph?.nodes.length ? (
              <AttackGraph snapshot={graph} height={380} fill />
            ) : (
              <Constellation />
            )}
          </div>
        </div>
      </header>

      {/* --- measured band ------------------------------------------------ */}
      <section className="mx-auto max-w-[1400px] px-6 py-8">
        <div className="panel grid grid-cols-2 divide-line md:grid-cols-3 lg:grid-cols-6 lg:divide-x">
          <Figure value={pct(m.accuracy, 2)} label="accuracy" tone="var(--accent)" />
          <Figure value={pct(m.macroF1, 2)} label="macro F1" tone="var(--accent2)" />
          <Figure value={m.fpr.toFixed(4)} label="false-positive rate" tone="var(--violet)" />
          <Figure value={`${m.latencyP95s.toFixed(2)}s`} label="incident latency p95" tone="var(--blue)" />
          <Figure value={compact(m.records)} label="telemetry records" tone="var(--amber)" />
          <Figure
            value={`${compact(m.nodes)}/${compact(m.edges)}`}
            label="graph nodes / edges"
            tone="var(--rose)"
          />
        </div>
        <p className="label mt-2 px-1">
          measured on the held-out 15% test split · campaign-grouped, threshold fitted on
          validation only
        </p>
      </section>

      {/* --- pipeline ----------------------------------------------------- */}
      <section className="mx-auto max-w-[1400px] px-6 py-8">
        <SectionHead
          eyebrow="how it works"
          title="One event, five stages, one decision"
          blurb="Every event that arrives is pushed through the whole pipeline — there is no batch step and no human in the path unless the ladder puts one there."
        />
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
          <Stage
            n="01"
            color="#22d3ee"
            title="Detect"
            body="A hybrid detector reads the 42-feature row, a transformer over the asset's last 8 events, and its SGC-propagated graph neighbourhood — then calibrates the escalation threshold against a false-positive budget."
            foot="8-way classification"
          />
          <Stage
            n="02"
            color="#60a5fa"
            title="Correlate"
            body="The event updates per-asset compromise state with time decay and links assets whose activity falls in the same window, so a chain of hops becomes one attack path with a severity and a blast radius."
            foot="dynamic attack evolution graph"
          />
          <Stage
            n="03"
            color="#a78bfa"
            title="Predict"
            body="A GNN ranks every reachable asset by the probability it is the attacker's next hop, while Graph-RAG retrieves matching ATT&CK technique cards and comparable historical campaigns."
            foot={`MRR ${m.mrr.toFixed(3)} vs ${m.oracleMrr.toFixed(3)} oracle ceiling`}
          />
          <Stage
            n="04"
            color="#fbbf24"
            title="Decide & respond"
            body="Four agents argue the case in two phases, their confidences fuse with an agreement adjustment, and a duelling double-DQN picks the control that contains the most damage for the least disruption."
            foot={`policy reward ${m.rlReward.toFixed(2)} vs ${m.isolateReward.toFixed(2)} always-isolate`}
          />
        </div>
      </section>

      {/* --- the stealth argument ----------------------------------------- */}
      <section className="mx-auto max-w-[1400px] px-6 py-8">
        <div className="grid gap-4 lg:grid-cols-[1.1fr_1fr]">
          <div className="panel p-6">
            <SectionHead
              eyebrow="why hybrid"
              title="The rows a single record cannot resolve"
              blurb="11% of attack records are emitted in stealth mode with an attenuated per-record signature. A reference gradient-boosting classifier gets ~65% of them from the row alone — they are recoverable only from the asset's temporal history and its position in the graph. That gap is the entire reason the architecture has three branches instead of one."
            />
            <div className="mt-5 grid grid-cols-3 gap-3">
              <Compare label="clear records" value={pct(m.clear, 2)} tone="var(--accent)" />
              <Compare label="stealth records" value={pct(m.stealth, 2)} tone="var(--violet)" />
              <Compare
                label="stealth · Bi-LSTM baseline"
                value={pct(m.baselineStealth, 2)}
                tone="var(--text-mute)"
              />
            </div>
          </div>

          <div className="panel p-6">
            <SectionHead
              eyebrow="the check that matters"
              title="Four agents, not four views of one softmax"
              blurb="The planner scales its urgency by peer corroboration, and the orchestrator discounts the decision when the detector is certain but forensics found no supporting structure. That is what stops one loud row from isolating production."
            />
            <ul className="mt-4 grid gap-2 sm:grid-cols-2">
              {[
                ["Threat detection", "#22d3ee", "phase 1", "Is this real, and what is it?"],
                ["Forensic analysis", "#a78bfa", "phase 1", "What happened, in order?"],
                ["Policy generation", "#34d399", "phase 2", "Which guardrail was missing?"],
                ["Mitigation planning", "#fbbf24", "phase 2", "What do we do, at what cost?"],
              ].map(([name, color, phase, q]) => (
                <li
                  key={name}
                  className="rounded-lg border px-3 py-2.5"
                  style={{ borderColor: `color-mix(in srgb, ${color} 28%, var(--line))` }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[13.5px] font-semibold" style={{ color }}>
                      {name}
                    </span>
                    <span className="label">{phase}</span>
                  </div>
                  <p className="mt-1 text-[12.5px] text-dim">{q}</p>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>

      {/* --- explore ------------------------------------------------------- */}
      <section className="mx-auto max-w-[1400px] px-6 py-8">
        <SectionHead
          eyebrow="explore"
          title="Six surfaces over the same running system"
          blurb="Nothing here is a mock-up: every page reads the live service, which is replaying events the models never trained on."
        />
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          <Card
            href="/console"
            glyph="◎"
            title="Operations console"
            body="Live KPIs, the attack graph, threat mix and the incident stream, with replay controls for pause, speed and reset."
          />
          <Card
            href="/graph"
            glyph="⬡"
            title="Attack graph"
            body="Full-size DAEG on tier rings with an asset inspector and a ranking of the assets whose compromise costs most."
          />
          <Card
            href="/incidents"
            glyph="▤"
            title="Incidents"
            body="The escalated events, searchable and filterable by decision rung and stealth flag."
          />
          <Card
            href="/assistant"
            glyph="⌁"
            title="Security assistant"
            body="Ask about the running system. The assistant answers only from read-only tools over live state, and shows you every read it made."
          />
          <Card
            href="/benchmarks"
            glyph="▥"
            title="Evaluation"
            body="Detection against the baseline, per-class F1, the confusion matrix, prediction against the oracle ceiling, policy comparison and latency scaling."
          />
          <Card
            href="/architecture"
            glyph="◈"
            title="Architecture"
            body="The pipeline stage by stage, the evaluation protocol, and the reasoning behind each design choice."
          />
          <div className="panel flex flex-col justify-between p-5">
            <div>
              <div className="label">run it yourself</div>
              <p className="mt-2 text-[13px] leading-relaxed text-dim">
                Everything runs end to end on CPU with no external service dependencies. The
                agent layer uses Gemini&apos;s free tier when an API key is present and a
                deterministic offline reasoner otherwise.
              </p>
            </div>
            <pre className="num mt-3 overflow-x-auto rounded-lg border border-line bg-[#080e1a] p-3 text-[12px] text-accent">
{`git clone … && cd cloudshieldgpt
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash scripts/run_all.sh    # build + train
bash scripts/run_ui.sh     # service + console`}
            </pre>
          </div>
        </div>
      </section>

      {/* --- footer -------------------------------------------------------- */}
      <footer className="mx-auto max-w-[1400px] px-6 py-10">
        <div className="panel p-6">
          <div className="grid gap-6 md:grid-cols-[1.4fr_1fr]">
            <div>
              <h3 className="text-[14px] font-semibold">On the corpus</h3>
              <p className="mt-2 max-w-2xl text-[13px] leading-relaxed text-dim">
                The paper&apos;s dataset is not publicly released, so the corpus here is
                synthesised to its stated shape — 2.45M records, 42 features, 8 classes, a
                185,000-node graph — with a difficulty structure frozen by a reference classifier
                <em> before any system model was trained</em>. Every model in the comparison
                shares that identical corpus, split, scaler, loss and operating point, which is
                why the relative results are the load-bearing evidence and the absolute headline
                numbers should be read alongside that one calibration choice.
              </p>
            </div>
            <div>
              <h3 className="text-[14px] font-semibold">Built with</h3>
              <ul className="mt-2 space-y-1 text-[13px] text-dim">
                <li>PyTorch (CPU) · FastAPI · NumPy</li>
                <li>Next.js App Router · TypeScript · Tailwind</li>
                <li>Hand-rolled SVG charts · 2D-canvas graph</li>
                <li>Gemini free tier or an offline reasoner behind the agents</li>
              </ul>
            </div>
          </div>
          <div className="label mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-line/60 pt-4">
            <span>CloudShieldGPT++ · autonomous cloud SOC</span>
            <Link href="/console" className="hover:text-accent">
              open the console →
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}

/* ---------------------------------------------------------------- pieces */

function LandingNav({ online }: { online: boolean }) {
  const links = [
    ["/console", "Console"],
    ["/graph", "Graph"],
    ["/incidents", "Incidents"],
    ["/assistant", "Assistant"],
    ["/benchmarks", "Evaluation"],
    ["/architecture", "Architecture"],
  ];
  return (
    <nav className="sticky top-0 z-40 border-b border-line bg-[#05070d]/80 backdrop-blur">
      <div className="mx-auto flex max-w-[1400px] items-center gap-5 px-6 py-3.5">
        <Link href="/" className="flex items-center gap-2.5">
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden>
            <defs>
              <linearGradient id="mark" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="#22d3ee" />
                <stop offset="100%" stopColor="#a78bfa" />
              </linearGradient>
            </defs>
            <path
              d="M16 2.5 4.5 7v9.2C4.5 23 9.4 28.3 16 30.5c6.6-2.2 11.5-7.5 11.5-14.3V7z"
              fill="url(#mark)"
              fillOpacity="0.14"
              stroke="url(#mark)"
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
          <span className="text-[15px] font-semibold tracking-tight">
            CloudShield<span className="text-accent">GPT++</span>
          </span>
        </Link>

        <div className="ml-auto hidden items-center gap-1 md:flex">
          {links.map(([href, label]) => (
            <Link
              key={href}
              href={href}
              className="rounded-lg px-3 py-1.5 text-[13.5px] text-dim transition-colors hover:bg-[#101a2e] hover:text-text"
            >
              {label}
            </Link>
          ))}
        </div>

        <span
          className="flex items-center gap-2 rounded-full border border-line px-2.5 py-1"
          title={online ? "pipeline service reachable" : "pipeline service not reachable"}
        >
          <span
            className={`h-[6px] w-[6px] rounded-full ${online ? "live-dot" : ""}`}
            style={{
              background: online ? "var(--accent-2)" : "var(--text-mute)",
              color: online ? "var(--accent-2)" : undefined,
            }}
          />
          <span className="label" style={{ color: online ? "var(--accent-2)" : undefined }}>
            {online ? "system live" : "offline"}
          </span>
        </span>
      </div>
    </nav>
  );
}

function SectionHead({
  eyebrow,
  title,
  blurb,
}: {
  eyebrow: string;
  title: string;
  blurb: string;
}) {
  return (
    <div className="mb-5 max-w-3xl">
      <div className="label">{eyebrow}</div>
      <h2 className="mt-1.5 text-[26px] leading-tight font-semibold tracking-tight">{title}</h2>
      <p className="mt-2 text-[14px] leading-relaxed text-dim">{blurb}</p>
    </div>
  );
}

function Figure({ value, label, tone }: { value: string; label: string; tone: string }) {
  return (
    <div className="px-5 py-5">
      <div className="num text-[26px] leading-none font-semibold" style={{ color: tone }}>
        {value}
      </div>
      <div className="label mt-1.5">{label}</div>
    </div>
  );
}

function Stage({
  n,
  color,
  title,
  body,
  foot,
}: {
  n: string;
  color: string;
  title: string;
  body: string;
  foot: string;
}) {
  return (
    <article
      className="panel relative overflow-hidden p-5 transition-colors"
      style={{ borderColor: `color-mix(in srgb, ${color} 22%, var(--line))` }}
    >
      <div
        className="absolute inset-x-0 top-0 h-px"
        style={{ background: `linear-gradient(90deg, ${color}, transparent)` }}
      />
      <div className="num text-[12px]" style={{ color }}>
        {n}
      </div>
      <h3 className="mt-1 text-[16px] font-semibold">{title}</h3>
      <p className="mt-2 text-[13px] leading-relaxed text-dim">{body}</p>
      <p className="label mt-3 border-t border-line/60 pt-2.5" style={{ color }}>
        {foot}
      </p>
    </article>
  );
}

function Compare({ label, value, tone }: { label: string; value: string; tone: string }) {
  return (
    <div className="rounded-xl border border-line bg-[#080e1a] px-3 py-3">
      <div className="num text-[22px] leading-none font-semibold" style={{ color: tone }}>
        {value}
      </div>
      <div className="label mt-1.5">{label}</div>
    </div>
  );
}

function Card({
  href,
  glyph,
  title,
  body,
}: {
  href: string;
  glyph: string;
  title: string;
  body: string;
}) {
  return (
    <Link
      href={href}
      className="panel group flex flex-col p-5 transition-colors hover:border-accent/45"
    >
      <div className="flex items-center gap-2.5">
        <span className="num grid h-8 w-8 place-items-center rounded-lg bg-[#101c30] text-[15px] text-accent">
          {glyph}
        </span>
        <h3 className="text-[15px] font-semibold">{title}</h3>
        <span className="ml-auto text-mute transition-transform group-hover:translate-x-0.5 group-hover:text-accent">
          →
        </span>
      </div>
      <p className="mt-2.5 text-[13px] leading-relaxed text-dim">{body}</p>
    </Link>
  );
}

/** Decorative stand-in for the graph while the service is unreachable. */
function Constellation() {
  const nodes = [
    [50, 18], [22, 33], [78, 33], [12, 58], [50, 46], [88, 58],
    [30, 74], [70, 74], [50, 88],
  ];
  const links: [number, number][] = [
    [0, 1], [0, 2], [1, 4], [2, 4], [1, 3], [2, 5], [4, 6], [4, 7], [6, 8], [7, 8], [3, 6], [5, 7],
  ];
  return (
    <div className="relative flex-1">
      <svg viewBox="0 0 100 100" preserveAspectRatio="xMidYMid meet" className="h-full w-full">
        {[42, 30, 18].map((r) => (
          <circle
            key={r}
            cx="50"
            cy="53"
            r={r}
            fill="none"
            stroke="#16223c"
            strokeDasharray="1 3"
            strokeWidth="0.4"
          />
        ))}
        {links.map(([a, b], i) => (
          <line
            key={i}
            x1={nodes[a][0]}
            y1={nodes[a][1]}
            x2={nodes[b][0]}
            y2={nodes[b][1]}
            stroke="#22d3ee"
            strokeOpacity="0.22"
            strokeWidth="0.35"
          />
        ))}
        {nodes.map(([x, y], i) => (
          <g key={i}>
            <circle cx={x} cy={y} r={i % 3 === 0 ? 2.6 : 1.9} fill="#22d3ee" fillOpacity="0.22" />
            <circle
              cx={x}
              cy={y}
              r={i % 3 === 0 ? 2.6 : 1.9}
              fill="none"
              stroke={i % 4 === 0 ? "#a78bfa" : "#22d3ee"}
              strokeOpacity="0.7"
              strokeWidth="0.35"
            />
          </g>
        ))}
      </svg>
      <div className="absolute inset-x-0 bottom-4 text-center">
        <span className="label">illustration · not live data</span>
      </div>
    </div>
  );
}
